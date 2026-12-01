"""Copy your function cells from workbook.ipynb into metrics.py.

Every code cell whose first line is `# export` is copied, in notebook order.
The tearsheet imports metrics.py, so it always runs exactly the code in your
notebook. Run it with:

    python export.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "workbook.ipynb"
TARGET = HERE / "metrics.py"

HEADER = '''"""GENERATED FILE - do not edit by hand.

Made by export.py from the `# export` cells in workbook.ipynb.
Edit the notebook, then run `python export.py` again.
"""
import math

import numpy as np
import pandas as pd
'''


def export() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    blocks, names = [], []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        lines = src.splitlines()
        if not lines or lines[0].strip() != "# export":
            continue
        body = "\n".join(lines[1:]).strip("\n")
        blocks.append(body)
        names += [ln.split("(")[0][4:].strip() for ln in lines if ln.startswith("def ")]

    code = HEADER + "\n\n" + "\n\n\n".join(blocks) + "\n"
    compile(code, str(TARGET), "exec")          # stop here if the notebook has a syntax error
    TARGET.write_text(code, encoding="utf-8")
    return names


if __name__ == "__main__":
    try:
        names = export()
    except SyntaxError as exc:
        sys.exit(f"Not exported: syntax error in an export cell, line {exc.lineno}: {exc.msg}")
    print(f"Exported {len(names)} function(s) to metrics.py: {', '.join(names) or '(none yet)'}")
