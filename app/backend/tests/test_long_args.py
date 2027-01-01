import json
import subprocess
import sys

from backend.core import long_args
from stream_translator_gpt.long_args import expand


def _command(terms):
    glossary = json.dumps({f'用語{i}': f'"譯"{i}' for i in range(terms)}, ensure_ascii=False)
    return [sys.executable, '-c', 'pass', '--hy_mt2_aliases', glossary, '--openai_api_key', 'secret',
            '--translation_glossary', glossary, 'loopback']


def _options(argv):
    return {argv[i]: argv[i + 1] for i in range(3, len(argv) - 1, 2)}


def test_short_command_is_unchanged():
    command = _command(3)
    assert long_args.shorten(command) == (command, None)


def test_long_command_launches_and_round_trips():
    command = _command(3000)
    short, path = long_args.shorten(command)
    assert subprocess.run(short, timeout=30).returncode == 0
    assert 'secret' not in path.read_text(encoding='utf-8')
    assert short[-1] == 'loopback'
    expand(short)
    assert not path.exists()
    assert short[-1] == 'loopback'
    assert _options(short) == _options(command)
