"""Blind comparison of local translation prompts. See ../SKILL.md."""
import argparse
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
for folder in (ROOT / ".claude/skills/refine-jpop-glossary/scripts", ROOT / "app", ROOT / "stream-translator-gpt"):
    sys.path.insert(0, str(folder))

import glossary_tool as glossary  # noqa: E402

PORT = 8081
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def read_json(path):
    if not Path(path).exists():
        sys.exit(f"找不到 {path}，請先完成前面的步驟")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def sources(app, session):
    """Source lines as the translator receives them, after alias correction."""
    from stream_translator_gpt.asr_postprocessor import ASRTermCorrector
    corrector = ASRTermCorrector(glossary.vocabulary(glossary.read_terms())["asr_rules"])
    return [corrector.apply(row["source"]) for row in glossary.read_session(app, session)]


def references(work):
    lines = (work / "ref.txt").read_text(encoding="utf-8").splitlines()
    return dict(line.split(" ", 1) for line in lines if " " in line.strip())


def cmd_lines(args):
    if (args.work / "pick.json").exists():
        sys.exit("此工作區已抽過句子，請換新的資料夾")
    seen = {key for folder in args.exclude for key in read_json(Path(folder) / "pick.json")}
    picked = {}
    for session in args.sessions:
        src, tag = sources(args.app, session), session[-6:]
        pool = [i for i, text in enumerate(src)
                if i >= 12 and args.min <= len(text) <= args.max and f"{tag}:{i + 1}" not in seen]
        for i in sorted(random.Random(args.seed).sample(pool, min(args.count, len(pool)))):
            picked[f"{tag}:{i + 1}"] = [session, i]
            print(f"{tag}:{i + 1} [{' / '.join(src[max(0, i - 3):i])[-110:]}] >> {src[i]}")
    args.work.mkdir(parents=True, exist_ok=True)
    write_json(args.work / "pick.json", picked)


def ask(prompt, max_tokens=200):
    time.sleep(0.12)  # Leave gaps so a game or browser can use the GPU.
    body = {"temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def translate(src, i, session, option, index):
    from stream_translator_gpt.hy_mt3 import native_prompt, select_terms
    settings = SimpleNamespace(max_terms=10, context_window=option.get("window", 3), max_context_chars=1000,
                               style=True, style_text=option.get("style", glossary.STYLE), preferences="")
    previous = src[max(0, i - settings.context_window):i]
    hits, background = select_terms(index, src[i], previous, settings, False, ())
    note = option.get("note", "")
    if isinstance(note, dict):
        note = next((text for key, text in note.items() if session.endswith(key)), "")
    shown = ([note] if note else []) + previous
    settings.context_window = len(shown)
    return ask(native_prompt(SimpleNamespace(
        source_text=src[i], target_language="Traditional Chinese", repair=False, previous_sources=shown,
        previous_original="", mt3_context_terms=background, glossary=hits, candidates={}, preserve_elements=()),
        settings, "", "")).replace("\n", " / ")


def configured_model(value):
    """The app's own llama.cpp model path, wherever its settings keep it."""
    if isinstance(value, dict):
        found = value.get("model_path")
        if isinstance(found, str) and found.lower().endswith(".gguf"):
            return found
        return next((path for path in map(configured_model, value.values()) if path), "")
    return ""


def cmd_run(args):
    from stream_translator_gpt.hy_mt3 import TermIndex
    variants, picked, ref = read_json(args.work / "variants.json"), read_json(args.work / "pick.json"), references(args.work)
    if "base" not in variants:
        sys.exit("variants.json 需要 base")
    unknown = ref.keys() - picked.keys()
    if unknown:
        sys.exit(f"ref.txt 有不在抽樣中的編號：{sorted(unknown)}")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            sys.exit(f"連接埠 {PORT} 使用中，翻譯服務可能正在執行")
    server = next(iter(sorted(args.app.glob("llama/runtimes/*/llama-server.exe"), reverse=True)), None)
    model = args.model or Path(configured_model(glossary.load_config(args.app)))
    if server is None or not model.is_file():
        sys.exit("找不到 llama-server 或模型檔，請用 --app、--model 指定")
    process = subprocess.Popen(
        [str(server), "-m", str(model), "-ngl", "99", "-c", "4096", "-np", "1", "-t", "1", "-tb", "1",
         "--poll", "0", "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "IDLE_PRIORITY_CLASS", 0))
    try:
        for _ in range(90):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).close()
                break
            except OSError:
                time.sleep(1)
        else:
            sys.exit("翻譯服務沒有啟動")
        index = TermIndex(glossary.vocabulary(glossary.read_terms())["translation_terms"])
        src, results = {}, {}
        for n, key in enumerate(ref, 1):
            session, i = picked[key]
            if session not in src:
                src[session] = sources(args.app, session)
            lines = src[session]
            results[key] = {"source": lines[i], "out": {
                name: translate(lines, i, session, option, index)
                for name, option in variants.items()}}
            if n % 10 == 0:
                print(f"{n}/{len(ref)}", flush=True)
        write_json(args.work / "results.json", results)
    finally:
        process.kill()


def sheet(work):
    """Distinct translations per line in a fixed shuffled order; identical lines are left out."""
    rng, rows = random.Random(0), {}
    for key, row in read_json(work / "results.json").items():
        options = sorted(set(row["out"].values()))
        rng.shuffle(options)
        if len(options) > 1:
            rows[key] = (row, options)
    return rows


def cmd_sheet(args):
    ref = references(args.work)
    for key, (row, options) in sheet(args.work).items():
        print(f"{key} {row['source']}\n   參考 {ref[key]}")
        for letter, text in zip(LETTERS, options):
            print(f"   {letter} {text}")


def cmd_score(args):
    rows, scores = sheet(args.work), read_json(args.work / "scores.json")
    wrong = [key for key, (_, options) in rows.items()
             if len(scores.get(key, "")) != len(options) or set(scores[key]) - set("012")]
    if wrong:
        sys.exit(f"尚未評完或分數格式不對：{wrong}")
    names = list(next(iter(rows.values()))[0]["out"])
    points = {name: {key: int(scores[key][options.index(row["out"][name])])
                     for key, (row, options) in rows.items()} for name in names}
    print(f"共 {len(read_json(args.work / 'results.json'))} 句，{len(rows)} 句譯文不同，滿分 {2 * len(rows)}")
    for name in names:
        better = [key for key in rows if points[name][key] > points["base"][key]]
        worse = [key for key in rows if points[name][key] < points["base"][key]]
        print(f"{name}: {sum(points[name].values())} 分，變好 {len(better)}，變差 {len(worse)}")
        if name != "base":
            print(f"   變好 {' '.join(better)}\n   變差 {' '.join(worse)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--app", type=Path, default=Path(os.environ.get("STREAM_TRANSLATOR_HOME", glossary.DEFAULT_APP)))
    parser.add_argument("--model", type=Path, help="預設使用程式設定中的翻譯模型")
    commands = parser.add_subparsers(dest="command", required=True)
    lines = commands.add_parser("lines")
    lines.add_argument("sessions", nargs="+")
    lines.add_argument("--count", type=int, default=40)
    lines.add_argument("--seed", type=int, default=1)
    lines.add_argument("--min", type=int, default=8)
    lines.add_argument("--max", type=int, default=60)
    lines.add_argument("--exclude", nargs="*", default=[])
    for name in ("run", "sheet", "score"):
        commands.add_parser(name)
    args = parser.parse_args()
    globals()[f"cmd_{args.command}"](args)


if __name__ == "__main__":
    main()
