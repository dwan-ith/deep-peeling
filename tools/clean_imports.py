"""Remove the unused imports reported by pyflakes (safe, import-line only)."""

import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

PATTERN = re.compile(r"^(?P<file>[^:]+):(?P<line>\d+):\d+: '(?P<name>[^']+)' imported but unused$")


def main() -> int:
    out = subprocess.run(
        [sys.executable, "-m", "pyflakes", "neural_circuits", "tests", "experiments", "web"],
        capture_output=True,
        text=True,
    ).stdout

    per_file = defaultdict(set)
    for line in out.splitlines():
        m = PATTERN.match(line.strip())
        if not m:
            continue
        name = m.group("name").split(".")[-1].split(" as ")[-1]
        per_file[m.group("file")].add(name)

    for path, names in per_file.items():
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        lines = text.splitlines(keepends=True)
        # work on multi-line "from x import (\n ... \n)" blocks
        out_lines = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if line.rstrip().endswith("import ("):
                block = [line]
                j = i + 1
                while j < len(lines) and lines[j].strip() != ")":
                    block.append(lines[j])
                    j += 1
                block.append(lines[j] if j < len(lines) else ")\n")
                kept = [block[0]]
                for entry in block[1:-1]:
                    token = entry.strip().rstrip(",")
                    if token and token.split(" as ")[-1].strip() in names:
                        continue
                    kept.append(entry)
                if len(kept) == 2:  # nothing left besides the opening line
                    i = j + 1
                    continue
                kept.append(block[-1])
                out_lines.extend(kept)
                i = j + 1
                continue
            m = re.match(r"^(from [\w.]+ import )(.+?)(\s*#.*)?$", line.rstrip("\n"))
            if m and "(" not in line:
                head, names_part, comment = m.group(1), m.group(2), m.group(3) or ""
                items = [n.strip() for n in names_part.split(",")]
                kept = [
                    n for n in items
                    if n and n.split(" as ")[-1].strip() not in names
                ]
                if not kept:
                    i += 1
                    continue
                if len(kept) != len(items):
                    line = f"{head}{', '.join(kept)}{comment}\n"
            out_lines.append(line)
            i += 1
        p.write_text("".join(out_lines), encoding="utf-8")
        print(f"cleaned {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
