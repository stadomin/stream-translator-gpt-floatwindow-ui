"""Find where new speech starts when earlier audio is decoded again as context.

Token times drift by a few hundred milliseconds, so cutting by time alone repeats
or drops characters at the seam. What the previous line already showed is a
better guide: continue right after it.
"""
from __future__ import annotations

import re
import unicodedata

WINDOW_SECONDS = 0.4  # how far token times may drift from the real cut
MIN_MATCH = 2         # shorter agreement is probably a coincidence
COMPARE_CHARS = 12


def _plain(text: str) -> str:
    """Keep only spoken characters; punctuation differs between decodes."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text))


def join_tokens(tokens) -> str:
    """Join tokens, including byte pieces of one character such as <0xE3>."""
    data = bytearray()
    for token in tokens:
        byte = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", token)
        data.extend(bytes([int(byte[1], 16)]) if byte else token.encode("utf-8"))
    return data.decode("utf-8")


def _shared_ending(left: str, right: str) -> int:
    size = 0
    for a, b in zip(reversed(left[-COMPARE_CHARS:]), reversed(right[-COMPARE_CHARS:])):
        if a != b:
            break
        size += 1
    return size


def new_tokens(tokens, times, cut: float, previous_text: str) -> list[str]:
    """Tokens that the previous line did not show yet."""
    by_time = next((i for i, t in enumerate(times) if t >= cut), len(tokens))
    shown = _plain(previous_text)
    best, best_rank = list(tokens[by_time:]), None
    for i, (token, time) in enumerate(zip(tokens, times)):
        if abs(time - cut) > WINDOW_SECONDS:
            continue
        # One token can cover several characters on both sides of the cut.
        sizes = [len(token)] if token.startswith("<0x") else range(1, len(token) + 1)
        for size in sizes:
            try:
                before = _plain(join_tokens([*tokens[:i], token[:size]]))
            except UnicodeDecodeError:
                continue  # inside a multi-byte character
            # The cut can leave one wrong character at the end of the previous line.
            match = max(_shared_ending(before, shown), _shared_ending(before, shown[:-1]) - 1)
            rank = (match, size == len(token), -abs(i + 1 - by_time))
            if match >= MIN_MATCH and (best_rank is None or rank > best_rank):
                rest = [token[size:]] if size < len(token) else []
                best, best_rank = rest + list(tokens[i + 1:]), rank
    return best
