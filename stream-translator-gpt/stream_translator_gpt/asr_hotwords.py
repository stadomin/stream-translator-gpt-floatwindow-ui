"""Optional glossary hotwords for the Haas transducer.

Kept apart from the transcriber so upstream merges only meet two small hooks:
``configure`` (session start) and ``create_recognizer`` (model load).
Set STREAM_TRANSLATOR_HOTWORDS=off to restore greedy decoding.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

# 2.5 made the model write glossary words over silence in a real 52-minute stream; 1.5 did not.
SCORE = 1.5
MAX_WORDS = 400
_KANA = re.compile(r"[\u3040-\u30ff]+")
_words: list[str] = []


def enabled() -> bool:
    return os.environ.get("STREAM_TRANSLATOR_HOTWORDS", "").strip().lower() not in {"off", "0", "false"}


def select_words(glossary: dict, rules: list) -> list[str]:
    """Glossary originals worth boosting; known misrecognitions are never boosted."""
    misheard = {str(alias).casefold() for rule in rules if isinstance(rule, dict)
                for alias in rule.get("aliases") or []}
    canonicals = [rule.get("canonical") or "" for rule in rules if isinstance(rule, dict)]
    words = []
    for word in [*glossary, *canonicals]:
        word = str(word).strip()
        # Two-kana words collide with everyday speech (ヒス / キス).
        if len(word) < 2 or (len(word) < 3 and _KANA.fullmatch(word)) or word.casefold() in misheard:
            continue
        words.append(word)
    return list(dict.fromkeys(words))[:MAX_WORDS]


def _load(value, kind):
    try:
        value = json.loads(value) if isinstance(value, str) and value.strip() else value
    except ValueError:
        return kind()
    return value if isinstance(value, kind) else kind()


def configure(options: dict) -> None:
    """Set the words for this session; a resident recognizer picks them up on its next stream."""
    _words[:] = select_words(_load(options.get("translation_glossary"), dict),
                             _load(options.get("asr_correction_rules"), list)) if enabled() else []


def load_tokens(path) -> set[str]:
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    return {line.rsplit(" ", 1)[0] for line in lines if " " in line}


def tokenize(word: str, tokens: set[str]) -> list[str] | None:
    """Greedy longest match, or None when the model cannot spell the word."""
    pieces, i = [], 0
    while i < len(word):
        for end in range(len(word), i, -1):
            if word[i:end] in tokens:
                pieces.append(word[i:end])
                i = end
                break
        else:
            return None
    return pieces


class HotwordRecognizer:
    """Adds the current session's hotwords to every stream."""

    def __init__(self, recognizer, tokens: set[str]):
        self._recognizer = recognizer
        self._tokens = tokens
        self._key = None
        self._hotwords = ""

    def create_stream(self):
        key = tuple(_words)
        if key != self._key:
            spelled = [tokenize(word, self._tokens) for word in key]
            self._hotwords = "/".join(" ".join(pieces) for pieces in spelled if pieces)
            self._key = key
        if not self._hotwords:
            return self._recognizer.create_stream()
        return self._recognizer.create_stream(hotwords=self._hotwords)

    def decode_stream(self, stream):
        self._recognizer.decode_stream(stream)


def create_recognizer(factory, tokens_path, *, boost=True, **options):
    """Beam search with hotwords, falling back to greedy when unavailable."""
    if boost and _words and enabled():
        try:
            recognizer = HotwordRecognizer(
                factory(**options, decoding_method="modified_beam_search", hotwords_score=SCORE,
                        modeling_unit="cjkchar"),
                load_tokens(tokens_path))
            recognizer.create_stream()
            return recognizer
        except Exception as exc:  # An unsupported runtime must not stop subtitles.
            logging.getLogger(__name__).warning("Hotwords unavailable, using greedy search: %s", exc)
    return factory(**options, decoding_method="greedy_search")
