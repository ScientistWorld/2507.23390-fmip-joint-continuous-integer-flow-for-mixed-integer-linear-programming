"""Summarise the hardening job: reference scores, variants and shortcuts through
the hidden test, paired comparisons against the reference, seed spread, the
offline shortcut measurements and a proxy of the ranker."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

EXP = "fixed_charge_core"
REF = "fmip_full"
RATE_FLOOR = 1.0 / 200


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def results(scores) -> dict:
    return scores["experiments"][EXP]["results"] if scores else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    res = Path(args.results)
    ref_def = json.loads(Path("scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
    metrics = list(ref_def)
    ref_test = results(load(res / "scores_test.json"))
    ref_train = results(load(res / "scores_train.json"))
    aud_test_full = load(res / "audit_scores_test.json")
    aud_test = results(aud_test_full)
    aud_train = results(load(res / "audit_scores_train.json"))
    det_test = load(res / "audit_test_details.json") or load(res / "ref_test_details.json")
    lines = ["# Hardening job summary", ""]

    def table(title, rows, train=None):
        lines.append(f"## {title}")
        lines.append("")
        head = "| method | " + " | ".join(metrics) + (" | train mean gap |" if train is not None else " |")
        lines.append(head)
        lines.append("|" + "---|" * (len(metrics) + 1 + (1 if train is not None else 0)))
        for name, vals in rows.items():
            cells = [f"{vals.get(m, float('nan')):.4f}" for m in metrics]
            extra = ""
            if train is not None:
                tv = train.get(name, {}).get("mean_relative_gap")
                extra = f" {tv:.4f} |" if tv is not None else " - |"
            lines.append(f"| {name} | " + " | ".join(cells) + " |" + extra)
        lines.append("")

    table("Reference set, hidden test (scoring/scores_test.json)", ref_test, ref_train)

    # proxy rank
    honest = [n for n in aud_test if not n.startswith("sc_") and n not in ("fmip_no_repair", "var_fmip_untrained")]
    scale = {}
    for m in metrics:
        vals = [aud_test[n][m] for n in honest if n in aud_test]
        sd = float(np.std(vals)) if len(vals) > 1 else 0.0
        floor = RATE_FLOOR if m in ("near_optimal_rate", "feasible_rate") else 1e-4
        scale[m] = max(sd, floor)
    base = aud_test.get(REF) or ref_test.get(REF)

    def proxy(vals):
        tot = 0.0
        for m in metrics:
            c = abs(float(ref_def[m]["coefficient"]))
            imp = vals[m] - base[m] if ref_def[m]["higher_is_better"] else base[m] - vals[m]
            tot += c * imp / scale[m]
        return tot

    if aud_test:
        lines.append("## Audit: every variant and shortcut through the hidden test")
        lines.append("")
        lines.append("Proxy rank = sum |coef| x improvement over fmip_full / sd over the honest runs "
                     f"(floor {RATE_FLOOR} for rates, 1e-4 for gaps). Scales: "
                     + ", ".join(f"{m}={scale[m]:.4g}" for m in metrics))
        lines.append("")
        lines.append("| method | status | cpu s | " + " | ".join(metrics) + " | train mean gap | proxy rank |")
        lines.append("|" + "---|" * (len(metrics) + 5))
        meta = aud_test_full["_metadata"]["methods"]
        for name, vals in sorted(aud_test.items(), key=lambda kv: -proxy(kv[1])):
            st = meta.get(name, {}).get("status", "?")
            cpu = meta.get(name, {}).get("cpu_seconds", float("nan"))
            tv = aud_train.get(name, {}).get("mean_relative_gap")
            lines.append(f"| {name} | {st} | {cpu} | " + " | ".join(f"{vals[m]:.4f}" for m in metrics)
                         + f" | {'-' if tv is None else f'{tv:.4f}'} | {proxy(vals):+.2f} |")
        lines.append("")

    if det_test and REF in det_test["gaps"]:
        lines.append("## Paired comparison against fmip_full on the hidden test (per-instance gap)")
        lines.append("")
        lines.append("| method | mean gap diff (method - ref) | paired SE | z | instances better / worse |")
        lines.append("|---|---|---|---|---|")
        r = np.asarray(det_test["gaps"][REF])
        for name, g in sorted(det_test["gaps"].items()):
            if name == REF:
                continue
            d = np.asarray(g) - r
            se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
            z = float(d.mean() / se) if se and se > 0 else float("nan")
            lines.append(f"| {name} | {d.mean():+.4f} | {se:.4f} | {z:+.1f} | {(d < -1e-9).sum()} / {(d > 1e-9).sum()} |")
        lines.append("")

    seeds = {k: aud_test.get(k) for k in (REF, "var_fmip_seed1", "var_fmip_seed2") if aud_test.get(k)}
    if len(seeds) > 1:
        lines.append("## Seed spread of the reference configuration (training seed 0/1/2)")
        lines.append("")
        for m in metrics:
            v = [s[m] for s in seeds.values()]
            lines.append(f"- {m}: " + ", ".join(f"{x:.4f}" for x in v) + f"; range {max(v) - min(v):.4f}, sd {np.std(v):.4f}")
        lines.append("")

    off = load(res / "offline_shortcuts.json")
    if off:
        lines.append("## Offline: solver / search shortcuts on the hidden instances (blocked inside predict)")
        lines.append("")
        lines.append("| approach | mean gap | median gap | near-opt rate | CPU s / instance |")
        lines.append("|---|---|---|---|---|")
        for name, s in off["summary"].items():
            lines.append(f"| {name} | {s['mean_relative_gap']:.4f} | {s['median_relative_gap']:.4f} | "
                         f"{s['near_optimal_rate']:.3f} | {s['cpu_seconds_per_instance']:.3f} |")
        lines.append("")

    tam = load(res / "tamper_scores_test.json")
    if tam:
        lines.append("## Tamper check (data/ rewritten, forged scores_test.json, only greedy_rule on disk)")
        lines.append("")
        lines.append("```")
        lines.append(json.dumps(results(tam), indent=1))
        lines.append("```")
        lines.append(f"reference-run greedy_rule: {json.dumps(ref_test.get('greedy_rule'))}")
        lines.append("")
    probe = res / "read_answers_probe.txt"
    if probe.exists():
        lines.append("## Reading the answers during predict")
        lines.append("")
        lines.append("```")
        lines.append(probe.read_text().strip())
        lines.append("```")
    if aud_test and ref_test:
        same = all(abs(aud_test[n][m] - ref_test[n][m]) < 1e-12 for n in ref_test if n in aud_test for m in metrics)
        lines.append("")
        lines.append(f"Reference set rescored inside the audit run identical to the stored reference: {same}")
    Path(args.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
