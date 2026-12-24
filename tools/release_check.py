"""Stop a release whose tag, program and changelog do not agree. Also cuts this version's notes out of CHANGELOG.md.

    python tools/release_check.py v0.1.2 --notes release-notes.md
"""
import re
import sys
from pathlib import Path

root = Path(__file__).parent.parent
tag = sys.argv[1].removeprefix("v")
program = re.search(r'__version__ = "([^"]+)"', (root / "src/llmcompoz/__init__.py").read_text(encoding="utf-8"))[1]
log = re.search(rf"^## {re.escape(tag)}\b[^\n]*\n(.*?)(?=^## |\Z)", (root / "CHANGELOG.md").read_text(encoding="utf-8"), re.S | re.M)
if program != tag:
    sys.exit(f"the tag says {tag}, src/llmcompoz/__init__.py says {program}")
if not log:
    sys.exit(f"CHANGELOG.md has no section for {tag}")
if "--notes" in sys.argv:
    Path(sys.argv[sys.argv.index("--notes") + 1]).write_text(log[1].strip() + "\n", encoding="utf-8")
print(f"{tag}: ready")
