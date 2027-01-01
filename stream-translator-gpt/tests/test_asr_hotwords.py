import json

import pytest

from stream_translator_gpt import asr_hotwords as hot


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("STREAM_TRANSLATOR_HOTWORDS", raising=False)
    monkeypatch.setattr(hot, "_words", [])


class _Recognizer:
    def __init__(self):
        self.streams = []

    def create_stream(self, hotwords=None):
        self.streams.append(hotwords)
        return object()


def _tokens(tmp_path):
    path = tmp_path / "tokens.txt"
    path.write_text("エ 0\nメ 1\nさん 2\nセ 3\nトリ 4\n", encoding="utf-8")
    return path


def _configure(glossary, rules=()):
    hot.configure({"translation_glossary": json.dumps(glossary), "asr_correction_rules": json.dumps(list(rules))})


def test_misheard_spellings_and_two_kana_words_are_not_boosted():
    words = hot.select_words({"エメさん": "Aimer", "えめさん": "Aimer", "ヒス": "hiss", "歌枠": "歌回"},
                             [{"canonical": "エメさん", "aliases": ["えめさん"]}])
    assert words == ["エメさん", "歌枠"]


def test_rule_targets_are_boosted_without_a_translation_glossary():
    hot.configure({"translation_glossary": None,
                   "asr_correction_rules": '[{"canonical":"セトリ","aliases":["せとり"]}]'})
    assert hot._words == ["セトリ"]


@pytest.mark.parametrize("value", ["not json", "[]", "", None, 3])
def test_bad_options_disable_hotwords(value):
    hot.configure({"translation_glossary": value, "asr_correction_rules": value})
    assert hot._words == []


def test_streams_follow_the_current_session_and_skip_unspellable_words(tmp_path):
    _configure({"エメさん": "Aimer", "鑫鑫": "x"})
    calls = []
    inner = _Recognizer()
    recognizer = hot.create_recognizer(lambda **kw: calls.append(kw) or inner, _tokens(tmp_path), provider="cpu")
    assert calls == [{"provider": "cpu", "decoding_method": "modified_beam_search",
                      "hotwords_score": hot.SCORE, "modeling_unit": "cjkchar"}]
    _configure({"セトリ": "setlist"})
    recognizer.create_stream()
    _configure({})
    recognizer.create_stream()
    assert inner.streams == ["エ メ さん", "セ トリ", None]


def test_no_words_or_opt_out_keeps_greedy(tmp_path, monkeypatch):
    factory = lambda **kw: kw["decoding_method"]
    assert hot.create_recognizer(factory, _tokens(tmp_path)) == "greedy_search"
    monkeypatch.setenv("STREAM_TRANSLATOR_HOTWORDS", "off")
    _configure({"エメさん": "Aimer"})
    assert hot.create_recognizer(factory, _tokens(tmp_path)) == "greedy_search"


def test_unsupported_runtime_falls_back_to_greedy(tmp_path):
    _configure({"エメさん": "Aimer"})

    def factory(**kw):
        if kw["decoding_method"] != "greedy_search":
            raise RuntimeError("unsupported")
        return "greedy"

    assert hot.create_recognizer(factory, _tokens(tmp_path)) == "greedy"
