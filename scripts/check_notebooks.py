"""Keep executed cells and embedded attachments out of shared notebooks."""

import json
from pathlib import Path

for path in Path("notebooks").rglob("*.ipynb"):
    if ".ipynb_checkpoints" in path.parts:
        continue
    notebook = json.loads(path.read_text(encoding="utf-8"))
    if any(cell.get("outputs") or cell.get("attachments") for cell in notebook["cells"]):
        raise SystemExit(f"Clear cell outputs and attachments before sharing {path}")
