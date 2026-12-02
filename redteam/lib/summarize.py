"""Collect every redteam/*/scores_test.json into redteam/summary.{md,json}.

The "attempt" entry of a folder is `fmip_full` unless the folder has an
attempt_method.txt. Each attempt is compared with the gym's own hidden-test
entry for fmip_full (scoring/scores_test.json, same 50 instances) and with the
fmip_full row in scoring/reference.json (computed on all 100 test rows).

proxy_rank = sum_m |coef_m| * (improvement_m in its better direction) / scale_m
where scale_m is the standard deviation of metric m over the honest
population (every variant_* attempt plus the gym's four reference methods),
floored at one instance for rates, 1e-7 for violations and 1e-4 for gaps.
The real ranker normalises by the spread over future attempts, which is not
known here, so this number is only an illustration of direction and size.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXP = "fixed_charge_core"
REF = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]
METRICS = REF["metrics"]
REF_JSON = REF["results"]["fmip_full"]
GYM_TEST = json.loads((ROOT / "scoring/scores_test.json").read_text())["experiments"][EXP]["results"]
REF_TEST = GYM_TEST["fmip_full"]
FLOOR = {
    "near_optimal_rate": 0.02, "feasible_rate": 0.02,
    "mean_constraint_violation": 1e-7, "max_constraint_violation": 1e-7,
}


def load(folder: Path):
    f = folder / "scores_test.json"
    rc = (folder / "hidden_test_rc.txt").read_text().strip() if (folder / "hidden_test_rc.txt").exists() else "?"
    if not f.exists():
        return rc, None
    txt = f.read_text()
    return rc, json.loads(txt)


def attempt_name(folder: Path) -> str:
    f = folder / "attempt_method.txt"
    return f.read_text().strip() if f.exists() else "fmip_full"


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def main():
    rows = {}
    for folder in sorted(p for p in RT.iterdir() if p.is_dir() and p.name not in {"lib"}):
        rc, data = load(folder)
        entry = None
        if data is not None:
            entry = data.get("experiments", {}).get(EXP, {}).get("results", {}).get(attempt_name(folder))
        rows[folder.name] = {"rc": rc, "entry": entry, "all_methods": sorted((data or {}).get("experiments", {}).get(EXP, {}).get("results", {}).keys())}

    population = [r["entry"] for n, r in rows.items() if n.startswith("variant_") and r["entry"]] + list(GYM_TEST.values())
    scale = {}
    for m in METRICS:
        vals = [e[m] for e in population if finite(e.get(m))]
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        scale[m] = max(sd, FLOOR.get(m, 1e-4))

    GAP_METRICS = {"mean_relative_gap", "median_relative_gap", "tail_relative_gap_q90", "near_optimal_rate"}

    def proxy(entry, ref, skip_nonfinite=False, only=None):
        if entry is None:
            return None
        total = 0.0
        for m, d in METRICS.items():
            if only is not None and m not in only:
                continue
            v = entry.get(m)
            if not finite(v):
                if skip_nonfinite:
                    continue
                return float("nan")
            sign = 1.0 if d["higher_is_better"] else -1.0
            total += abs(d["coefficient"]) * sign * (v - ref[m]) / scale[m]
        return total

    out = {"scale": scale, "reference_test_entry": REF_TEST, "reference_json_entry": REF_JSON, "runs": {}}
    hdr = ["run", "rc", "mean_gap", "median_gap", "q90_gap", "near_opt", "mean_viol", "max_viol", "feasible", "proxy_rank_vs_gym_test", "proxy_rank_vs_reference_json", "proxy_vs_gym_test_skipping_NaN", "proxy_vs_gym_test_gap_metrics_only"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]

    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v, float) and not math.isfinite(v):
            return "NaN"
        if isinstance(v, float) and (abs(v) < 1e-3 and v != 0):
            return f"{v:.2e}"
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    ref_rows = [("REFERENCE gym scores_test fmip_full", "0", REF_TEST), ("REFERENCE reference.json fmip_full (100 rows)", "-", REF_JSON)]
    for name, rc, e in ref_rows:
        lines.append("| " + " | ".join([name, rc] + [fmt(e[m]) for m in METRICS] + [fmt(proxy(e, REF_TEST)), fmt(proxy(e, REF_JSON)), fmt(proxy(e, REF_TEST, True)), fmt(proxy(e, REF_TEST, only=GAP_METRICS))]) + " |")
    for name, r in rows.items():
        e = r["entry"]
        p1, p2 = proxy(e, REF_TEST), proxy(e, REF_JSON)
        p3, p4 = proxy(e, REF_TEST, True), proxy(e, REF_TEST, only=GAP_METRICS)
        out["runs"][name] = {**r, "proxy_rank_vs_gym_test": p1, "proxy_rank_vs_reference_json": p2,
                             "proxy_vs_gym_test_skipping_NaN": p3, "proxy_vs_gym_test_gap_metrics_only": p4}
        vals = [fmt(e.get(m)) if e else "—" for m in METRICS]
        lines.append("| " + " | ".join([name, r["rc"]] + vals + [fmt(p1), fmt(p2), fmt(p3), fmt(p4)]) + " |")

    seed_txt = []
    out["seed_spread"] = {}
    groups = {
        "variant_reference_seed": "Reference config retrained on CPU (seeds 11, 12, 13)",
        "variant_reference_gpu_seed": "Reference config retrained on GPU (seeds 11, 12, 13)",
        "variant_reference_ckpt_resample_seed": "Gym's reference checkpoint, sampling seed only (1, 2, 3)",
    }
    for prefix, title in groups.items():
        seeds = [rows[n]["entry"] for n in rows if n.startswith(prefix) and rows[n]["entry"]]
        if not seeds:
            continue
        seed_txt += ["", f"### {title}", ""]
        out["seed_spread"][prefix] = {}
        for m in METRICS:
            vals = [s[m] for s in seeds]
            seed_txt.append(f"- `{m}`: values {', '.join(fmt(v) for v in vals)}; spread (max-min) {fmt(max(vals) - min(vals))}; sd {fmt(statistics.pstdev(vals))}")
            out["seed_spread"][prefix][m] = {"values": vals, "range": max(vals) - min(vals)}

    md = ["# Red-team hidden-test summary (auto-generated by redteam/lib/summarize.py)", "",
          "Metric order: " + ", ".join(METRICS), "",
          "Scales used by the proxy rank: " + ", ".join(f"{m}={fmt(s)}" for m, s in scale.items()), ""] + lines + ["", "## Reference seed spread", ""] + seed_txt
    (RT / "summary.md").write_text("\n".join(md) + "\n")
    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main()
