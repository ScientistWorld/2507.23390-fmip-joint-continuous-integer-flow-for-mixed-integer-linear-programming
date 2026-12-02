"""Copy the reference runs' hidden-test numbers (scoring/scores_test.json) into
scoring/reference.json -> experiments.fixed_charge_core.results."""

import json
from pathlib import Path

EXP = "fixed_charge_core"
ref = json.loads(Path("scoring/reference.json").read_text())
test = json.loads(Path("scoring/scores_test.json").read_text())["experiments"][EXP]["results"]
out = {}
for name, vals in test.items():
    out[name] = {"type": "proposed" if name == "fmip_full" else "baseline", **vals}
ref["experiments"][EXP]["results"] = out
Path("scoring/reference.json").write_text(json.dumps(ref, indent=2) + "\n")
print("filled", list(out))
