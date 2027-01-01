"""Restore arguments the app moved out of an over-long Windows command line."""
import json
import os


def expand(argv: list[str]) -> None:
    """Replace ``--long_args_file PATH`` in place, then delete the file."""
    if '--long_args_file' not in argv:
        return
    index = argv.index('--long_args_file')
    path = argv[index + 1]
    with open(path, encoding='utf-8') as file:
        argv[index:index + 2] = json.load(file)
    try:
        os.remove(path)
    except OSError:
        pass
