"""Count the GRIB files matched by a config's local-file globs.

Useful before launching a long prep: proves the patterns cover the intended
period instead of silently matching far fewer files than expected.
"""

import sys
from pathlib import Path

from mdt.config import load_config


def main(config_path: str) -> int:
    config = load_config(config_path)
    measured = 0
    for name, details in config.data.items():
        kwargs = details.get("kwargs") or details.get("options") or {}
        patterns = kwargs.get("files")
        if not patterns:
            continue
        patterns = [patterns] if isinstance(patterns, str) else list(patterns)
        total = 0
        empty = []
        for pattern in patterns:
            path = Path(str(pattern))
            root = Path(path.anchor or ".")
            relative = str(path.relative_to(path.anchor)) if path.is_absolute() else str(path)
            matches = list(root.glob(relative))
            total += len(matches)
            if not matches:
                empty.append(str(pattern))
        print(f"{name}: {len(patterns)} pattern(s) -> {total} file(s), {len(empty)} empty pattern(s)")
        for pattern in empty:
            print(f"  EMPTY: {pattern}")
        measured += total
    print(f"TOTAL matched files: {measured}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
