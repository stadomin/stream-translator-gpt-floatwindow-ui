"""Keep the engine command under the Windows 32,767-character limit.

The glossary travels as JSON arguments, twice for some model families. Long
commands hand those values over in a temporary file, which the engine reads and
deletes (stream_translator_gpt/long_args.py).
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

MAX_COMMAND_CHARS = 30000
# Bulk vocabulary only. Credentials must never be written to the file.
BULK_ARGS = frozenset({
    '--translation_glossary', '--hy_mt2_aliases', '--index_translate_aliases',
    '--asr_correction_rules', '--gemini_transcription_vocabulary',
})


def _command_chars(cmd: list[str]) -> int:
    return len(subprocess.list2cmdline(cmd).encode('utf-16-le')) // 2


def shorten(cmd: list[str]) -> tuple[list[str], Path | None]:
    """Return a launchable command and the file holding its moved arguments."""
    if _command_chars(cmd) <= MAX_COMMAND_CHARS:
        return cmd, None
    kept, moved, first, i = [], [], None, 0
    while i < len(cmd):
        if cmd[i] in BULK_ARGS and i + 1 < len(cmd):
            first = len(kept) if first is None else first
            moved += cmd[i:i + 2]
            i += 2
        else:
            kept.append(cmd[i])
            i += 1
    if not moved:
        return cmd, None
    handle, name = tempfile.mkstemp(prefix='stream-translator-args-', suffix='.json')
    with os.fdopen(handle, 'w', encoding='utf-8') as file:
        json.dump(moved, file, ensure_ascii=False)
    kept[first:first] = ['--long_args_file', name]
    return kept, Path(name)
