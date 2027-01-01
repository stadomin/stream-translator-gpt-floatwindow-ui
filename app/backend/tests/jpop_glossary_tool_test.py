import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "glossary_tool", ROOT / ".claude/skills/refine-jpop-glossary/scripts/glossary_tool.py")
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def _term(name, scope, translated="x"):
    return {"original": name, "translated": translated, "aliases": [], "scope": scope}


def _config():
    return {
        "translation": {"backend": "llama", "hy_mt2_style_text": "old"},
        "terminology": {
            "active_categories": ["general_chat", "custom_singers"],
            "custom_glossary_scopes": [{"value": "custom_singers", "label": "歌手直播"},
                                       {"value": "custom_mine", "label": "我的"}],
            "glossary_list": [_term("A", "custom_singers"), _term("B", "custom_mine"), _term("C", "all")],
        },
        "ui": {"session_presets": [{"id": "custom_singer_live"}, {"id": "custom_other"}]},
    }


def test_first_apply_replaces_old_categories_and_keeps_unrelated_ones():
    config = tool.merge_config(_config(), [_term("J", tool.SCOPE)], remove_old=True)
    assert [row["original"] for row in config["terminology"]["glossary_list"]] == ["B", "C", "J"]
    assert config["terminology"]["active_categories"] == [tool.SCOPE]
    assert [row["id"] for row in config["ui"]["session_presets"]] == ["custom_other", tool.SCOPE]
    assert config["ui"]["active_session_preset"] == tool.SCOPE
    assert config["translation"]["backend"] == "llama"


def test_later_apply_only_updates_terms():
    config = tool.merge_config(_config(), [_term("J", tool.SCOPE)], remove_old=True)
    config["ui"]["active_session_preset"] = "vtuber_chat"
    config["translation"]["hy_mt2_style_text"] = "mine"
    config = tool.merge_config(config, [_term("K", tool.SCOPE)])
    assert [row["original"] for row in config["terminology"]["glossary_list"]] == ["B", "C", "K"]
    assert config["ui"]["active_session_preset"] == "vtuber_chat"
    assert config["translation"]["hy_mt2_style_text"] == "mine"


def test_terms_added_in_the_app_are_kept_and_csv_wins_conflicts():
    config = {"terminology": {"glossary_list": [_term("J", tool.SCOPE, "app"), _term("N", tool.SCOPE)]}}
    terms, pulled = tool.pull_app_terms([_term("J", tool.SCOPE, "csv")], config)
    assert pulled == ["N"]
    assert [(t["original"], t["translated"]) for t in terms] == [("J", "csv"), ("N", "x")]


def test_shipped_glossary_has_no_duplicates_and_round_trips(tmp_path):
    terms = tool.read_terms()
    assert len({term["original"] for term in terms}) == len(terms)
    tool.write_terms(terms, tmp_path / "copy.csv")
    assert (tmp_path / "copy.csv").read_bytes() == tool.CSV_PATH.read_bytes().replace(b"\r\n", b"\n")


def test_preset_survives_the_apps_own_validation():
    from backend.core.session_presets import normalize_custom_presets
    result = normalize_custom_presets([tool.preset()])
    assert result[0]["id"] == tool.SCOPE
    assert result[0]["settings"] == tool.preset()["settings"]
