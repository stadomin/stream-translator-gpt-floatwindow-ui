"""檢視翻譯紀錄、試譯，並把 JPOP 術語庫套用到已安裝的 Stream Translator。

    sessions                     列出每場紀錄，標示是否已校正
    show <場次> [--start --end]  逐句顯示原文與譯文
    find <正規表示式>            在所有紀錄搜尋原文或譯文
    replay <場次> <句號...>      以目前術語庫重譯（需本機翻譯服務執行中）
    check                        檢查術語庫的重複、衝突與無效別名
    apply [--remove-old]         備份設定後套用（須先關閉程式）
    reviewed <場次>              標記為已校正
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import yaml

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "app"), str(REPO / "stream-translator-gpt")]
CSV_PATH = REPO / "glossaries" / "jpop_zh-TW.csv"
DEFAULT_APP = r"C:\Apps\StreamTranslator\StreamTranslator-win64-CPU"
HEADER = ["正確寫法", "譯法", "常見誤辨", "分類"]
SCOPE, LABEL = "custom_jpop", "JPOP"
OLD_SCOPES = {"custom_singers", "custom_singers_en"}
OLD_PRESETS = {"custom_singer_live", "custom_singer_live_mix"}
STYLE = (
    "自然口語的台灣繁體中文直播字幕，簡潔、忠於原文；少用「啦、啊、喔、耶、嘛」等語尾助詞，"
    "原文沒有的語氣不要加；音樂與演出用語可用常見英文，例如 live、MV、setlist、rehearsal；"
    "其餘用台灣繁體中文，不要用粵語字；歌詞照歌詞的語氣翻譯"
)


def read_terms(path: Path = CSV_PATH) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return [{
            "original": row["正確寫法"].strip(),
            "translated": row["譯法"].strip(),
            "aliases": [a.strip() for a in row["常見誤辨"].split("、") if a.strip()],
            "scope": SCOPE,
        } for row in csv.DictReader(handle) if row["正確寫法"].strip()]


def write_terms(terms: list[dict], path: Path = CSV_PATH) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        for term in terms:
            writer.writerow([term["original"], term["translated"], "、".join(term["aliases"]), LABEL])


def pull_app_terms(terms: list[dict], config: dict) -> tuple[list[dict], list[str]]:
    """保留使用者在程式內新增的 JPOP 詞條；同名詞條以 CSV 為準。"""
    known = {term["original"] for term in terms}
    extra = [
        {"original": row["original"], "translated": row.get("translated") or "",
         "aliases": list(row.get("aliases") or []), "scope": SCOPE}
        for row in config.get("terminology", {}).get("glossary_list", [])
        if row.get("scope") == SCOPE and row.get("original") and row["original"] not in known
    ]
    return terms + extra, [row["original"] for row in extra]


def preset() -> dict:
    return {
        "id": SCOPE, "name": LABEL, "builtin": False,
        "description": "歌手直播、VTuber 雜談與歌回共用的日→繁中設定",
        "settings": {
            "transcription": {"language": "ja"},
            "translation": {
                "target_language": "Traditional Chinese",
                "provisional_translation_mode": "original_preview",
                "startup_audio_buffer_mode": "low_latency",
                "hy_mt2_style_text": STYLE,
            },
            "terminology": {
                "use_terminology_glossary": True,
                "active_categories": [SCOPE],
                "contextual_disambiguation": True,
            },
        },
    }


def merge_config(config: dict, terms: list[dict], remove_old: bool = False) -> dict:
    drop = {SCOPE} | (OLD_SCOPES if remove_old else set())
    terminology = config.setdefault("terminology", {})
    terminology["glossary_list"] = [
        row for row in terminology.get("glossary_list", []) if row.get("scope") not in drop
    ] + terms
    terminology["custom_glossary_scopes"] = [
        row for row in terminology.get("custom_glossary_scopes", []) if row.get("value") not in drop
    ] + [{"value": SCOPE, "label": LABEL}]
    ui = config.setdefault("ui", {})
    existing = ui.get("session_presets") or []
    first_time = not any(row.get("id") == SCOPE for row in existing)
    if remove_old:
        existing = [row for row in existing if row.get("id") not in OLD_PRESETS]
        terminology["active_categories"] = [
            c for c in terminology.get("active_categories", []) if c not in OLD_SCOPES]
    if first_time:  # 之後只更新詞條，不覆蓋使用者調過的設定
        existing = existing + [preset()]
        for section, values in preset()["settings"].items():
            config.setdefault(section, {}).update(values)
        ui["active_session_preset"] = SCOPE
    ui["session_presets"] = existing
    return config


def load_config(app: Path) -> dict:
    return yaml.safe_load((app / "config.yaml").read_text(encoding="utf-8"))


def read_session(app: Path, name: str) -> list[dict]:
    text = (app / "output" / f"{name.removesuffix('.srt')}.srt").read_text(encoding="utf-8-sig")
    rows = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.split("\n")
        if len(lines) >= 3:
            rows.append({"no": int(lines[0]), "time": lines[1].split(",")[0],
                         "source": lines[2], "target": " ".join(lines[3:])})
    return rows


def print_row(row: dict, prefix: str = "") -> None:
    print(f"{prefix}{row['no']}\t{row['time']}\t{row['source']}\t→ {row['target'] or '（無譯文）'}")


def reviewed_path(app: Path) -> Path:
    return app / "output" / "reviewed_sessions.json"


def read_reviewed(app: Path) -> dict:
    path = reviewed_path(app)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def vocabulary(terms: list[dict]) -> dict:
    from backend.core.hy_mt2_glossary_presets import session_vocabulary
    return session_vocabulary({"terminology": {"glossary_list": terms, "active_categories": [SCOPE]}})


def check(terms: list[dict]) -> list[str]:
    problems, seen, alias_owner = [], set(), {}
    usable = {rule["canonical"]: rule["aliases"] for rule in vocabulary(terms)["asr_rules"]}
    for term in terms:
        name = term["original"]
        if name in seen:
            problems.append(f"重複詞條：{name}")
        seen.add(name)
        for alias in term["aliases"]:
            if alias in alias_owner and alias_owner[alias] != name:
                problems.append(f"誤辨「{alias}」同時屬於 {alias_owner[alias]} 與 {name}")
            alias_owner[alias] = name
            if alias not in usable.get(name, []):
                problems.append(f"誤辨「{alias}」→ {name} 不會生效（與其他詞條的寫法重疊）")
            if len(alias) < 3 and not re.search(r"[一-鿿]", alias):
                problems.append(f"誤辨「{alias}」→ {name} 太短，容易改到其他字")
    return problems


def replay(app: Path, name: str, numbers: list[int]) -> None:
    from stream_translator_gpt.asr_postprocessor import ASRTermCorrector
    from stream_translator_gpt.hy_mt3 import TermIndex, native_prompt, select_terms
    config, vocab = load_config(app), vocabulary(read_terms())
    corrector, index = ASRTermCorrector(vocab["asr_rules"]), TermIndex(vocab["translation_terms"])
    settings = SimpleNamespace(max_terms=10, context_window=3, max_context_chars=1000, style=True,
                               style_text=STYLE, preferences="")
    url = config["translation"].get("hy_mt2_llama_cpp_url", "http://127.0.0.1:8081/v1").rstrip("/")
    rows = read_session(app, name)
    for position, row in enumerate(rows):
        if row["no"] not in numbers:
            continue
        source = corrector.apply(row["source"])
        previous = [corrector.apply(item["source"]) for item in rows[max(0, position - 3):position]]
        hits, background = select_terms(index, source, previous, settings, False, ())
        request = SimpleNamespace(
            source_text=source, target_language="Traditional Chinese", repair=False,
            previous_sources=previous, previous_original="", mt3_context_terms=background,
            glossary=hits, candidates={}, preserve_elements=())
        body = json.dumps({"temperature": 0, "max_tokens": 200, "messages": [
            {"role": "user", "content": native_prompt(request, settings, "", "")}]}).encode()
        call = urllib.request.Request(f"{url}/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(call, timeout=30) as response:
            result = json.load(response)["choices"][0]["message"]["content"].strip()
        print_row(row, "原 ")
        print(f"新 {row['no']}\t\t{source}\t→ {result}\n")


def app_running() -> bool:
    output = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Stream Translator.exe", "/NH"],
                            capture_output=True, text=True, errors="replace").stdout
    return "Stream Translator" in output


def apply(app: Path, remove_old: bool, drop: list[str] = ()) -> None:
    if app_running():
        raise SystemExit("Stream Translator 正在執行。請先關閉程式，否則設定可能被它覆寫。")
    path = app / "config.yaml"
    config = load_config(app)
    terms, pulled = pull_app_terms(read_terms(), config)
    # CSV 已刪除的詞條仍在程式設定中，未指明時會被當成使用者新增的詞條收回。
    terms = [term for term in terms if term["original"] not in drop]
    pulled = [name for name in pulled if name not in drop]
    if pulled:
        write_terms(terms)
        print("已把程式內新增的詞條收進 CSV：" + "、".join(pulled))
    content = yaml.safe_dump(merge_config(config, terms, remove_old), allow_unicode=True,
                             default_flow_style=False, sort_keys=False)
    backup = path.with_name(f"config.yaml.bak-{datetime.now():%Y%m%d-%H%M%S}")
    shutil.copy2(path, backup)
    # 直接寫入原檔，保留檔案權限。
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    print(f"已套用 {len(terms)} 個詞條，原設定備份在 {backup}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--app", type=Path, default=Path(os.environ.get("STREAM_TRANSLATOR_HOME", DEFAULT_APP)))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sessions")
    show = commands.add_parser("show")
    show.add_argument("session")
    show.add_argument("--start", type=int, default=1)
    show.add_argument("--end", type=int, default=10**9)
    commands.add_parser("find").add_argument("pattern")
    again = commands.add_parser("replay")
    again.add_argument("session")
    again.add_argument("numbers", type=int, nargs="+")
    commands.add_parser("check")
    applying = commands.add_parser("apply")
    applying.add_argument("--remove-old", action="store_true")
    applying.add_argument("--drop", nargs="+", default=[], metavar="詞", help="從程式移除 CSV 已刪除的詞條")
    commands.add_parser("reviewed").add_argument("session")
    args = parser.parse_args()
    names = sorted(path.stem for path in (args.app / "output").glob("*.srt"))

    if args.command == "sessions":
        done = read_reviewed(args.app)
        for name in names:
            rows = read_session(args.app, name)
            state = f"已校正到第 {done[name]} 句" if name in done else "未校正"
            print(f"{name}\t{len(rows)} 句\t{state}")
    elif args.command == "show":
        for row in read_session(args.app, args.session):
            if args.start <= row["no"] <= args.end:
                print_row(row)
    elif args.command == "find":
        for name in names:
            for row in read_session(args.app, name):
                if re.search(args.pattern, row["source"] + "\n" + row["target"], re.I):
                    print_row(row, f"{name}\t")
    elif args.command == "replay":
        replay(args.app, args.session, args.numbers)
    elif args.command == "check":
        terms = read_terms()
        problems = check(terms)
        print("\n".join(problems) or "沒有問題")
        print(f"共 {len(terms)} 個詞條")
    elif args.command == "apply":
        apply(args.app, args.remove_old, args.drop)
    elif args.command == "reviewed":
        done = read_reviewed(args.app)
        done[args.session] = read_session(args.app, args.session)[-1]["no"]
        reviewed_path(args.app).write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
