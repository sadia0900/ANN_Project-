"""Aggregate results from all 3 members into a unified report comparison table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def _row_from_entry(owner: str, name: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    tm = entry["test_metrics"]
    ci = entry.get("test_bootstrap_ci", {})
    f1_ci = ci.get("macro_f1", {})
    ba_ci = ci.get("balanced_accuracy", {})
    cal = entry.get("calibration_e7", {})
    return {
        "owner": owner,
        "run_name": name,
        "params": entry.get("trainable_params", ""),
        "best_epoch": entry.get("best_epoch", ""),
        "val_macro_f1": round(float(entry.get("best_val_macro_f1", 0.0)), 4),
        "test_macro_f1": round(float(tm["macro_f1"]), 4),
        "macro_f1_95ci": (
            f"[{f1_ci['ci_low']:.4f}, {f1_ci['ci_high']:.4f}]" if "ci_low" in f1_ci else ""
        ),
        "test_balanced_acc": round(float(tm["balanced_accuracy"]), 4),
        "bal_acc_95ci": (
            f"[{ba_ci['ci_low']:.4f}, {ba_ci['ci_high']:.4f}]" if "ci_low" in ba_ci else ""
        ),
        "test_macro_pr_auc": (
            round(float(tm["macro_pr_auc"]), 4) if tm.get("macro_pr_auc") is not None else ""
        ),
        "test_accuracy": round(float(tm["accuracy"]), 4),
        "ece_before": round(float(cal["test_ece_before"]), 4) if "test_ece_before" in cal else "",
        "ece_after": round(float(cal["test_ece_after"]), 4) if "test_ece_after" in cal else "",
    }


def _halima_json_row(path: Path) -> Dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    val_d = d.get("val", {})
    test_d = d.get("test", {})
    rname = f"{d.get('model', path.stem)}_{d.get('split', 'patient')}_p{d.get('partition', 0)}"
    return {
        "owner": "Sadia Halima",
        "run_name": rname,
        "params": d.get("n_params", ""),
        "best_epoch": d.get("best_epoch", ""),
        "val_macro_f1": round(float(val_d.get("macro_f1", 0.0)), 4),
        "test_macro_f1": round(float(test_d.get("macro_f1", 0.0)), 4),
        "macro_f1_95ci": "",
        "test_balanced_acc": round(float(test_d.get("balanced_acc", 0.0)), 4),
        "bal_acc_95ci": "",
        "test_macro_pr_auc": "",
        "test_accuracy": "",
        "ece_before": "",
        "ece_after": "",
    }


def collect_all_rows(results_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    # Sadia Halima per-run JSONs (b1_*.json, b2_*.json)
    for pattern in ("b1_patient_p*.json", "b2_patient_p*.json", "b1_random_p*.json", "b2_random_p*.json"):
        for p in sorted(results_root.glob(pattern)):
            rows.append(_halima_json_row(p))

    # Sadia Halima summaries (results_sadia_halima* or sadia_halima*)
    for p in sorted(results_root.glob("*halima*/results_summary.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for rname, entry in data.get("runs", {}).items():
            rows.append(_row_from_entry("Sadia Halima", rname, entry))

    # Sadia Ahmad summaries
    for p in sorted(results_root.glob("*ahmad*/results_summary.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        for rname, entry in data.get("runs", {}).items():
            rows.append(_row_from_entry("Sadia Ahmad", rname, entry))

    # Saliha Waqas per-run metrics.json
    for p in sorted(results_root.glob("*waqas*/*/metrics.json")):
        entry = json.loads(p.read_text(encoding="utf-8"))
        rname = f"{entry.get('run', p.parent.name)}_p{entry.get('partition', 0)}"
        rows.append(_row_from_entry("Saliha Waqas", rname, entry))

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Build unified master comparison table from all 3 members' results.")
    ap.add_argument("--results-dir", type=str, default="results", help="Root folder containing member result dirs.")
    ap.add_argument("--out-dir", type=str, default="results/comparison")
    args = ap.parse_args()

    rows = collect_all_rows(Path(args.results_dir))
    if not rows:
        raise SystemExit(f"No result files found under '{args.results_dir}'.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "master_comparison.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "| Owner | Run | Params | Test Macro-F1 | 95% CI | Test BalAcc | PR-AUC | Accuracy | ECE (Before -> After) |",
        "| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        ece_str = f"{r['ece_before']} -> {r['ece_after']}" if r["ece_before"] != "" else "-"
        md_lines.append(
            f"| {r['owner']} | `{r['run_name']}` | {r['params']} | {r['test_macro_f1']} | "
            f"{r['macro_f1_95ci'] or '-'} | {r['test_balanced_acc']} | {r['test_macro_pr_auc'] or '-'} | "
            f"{r['test_accuracy']} | {ece_str} |"
        )
    md_path = out_dir / "master_comparison.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Wrote {len(rows)} rows -> {csv_path} and {md_path}")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
