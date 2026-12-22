#!/usr/bin/env python3
"""Report, checksum and compare runs. Standard library only.

  extract_run_log.py report  RUN_DIR...   write report.json and checksums.json
  extract_run_log.py verify  RUN_DIR...   check files against checksums.json
  extract_run_log.py extract RUN_DIR      per-epoch metrics as CSV on stdout
  extract_run_log.py compare RUN_DIR...   metrics and differing settings side by side
"""

import hashlib
import json
import sys
from pathlib import Path


def events(run: Path) -> list[dict]:
    lines = (run / "training.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line]


def build_report(run: Path) -> dict:
    log = events(run)
    config = next(e for e in log if e["event"] == "run_config")
    epochs = [e for e in log if e["event"] == "epoch"]
    final = next((e for e in log if e["event"] == "final"), None)
    skip = {"event", "t_seconds"}
    report = {
        "run": run.name,
        "status": "completed" if final else "incomplete",
        "objective": config["objective"],
        "run_config": {k: v for k, v in config.items() if k not in skip},
        "epochs_logged": len(epochs),
        "seconds": log[-1]["t_seconds"],
    }
    if final:
        report["final"] = {k: v for k, v in final.items() if k not in skip}
    if epochs:
        best = min(epochs, key=lambda e: e["val"]["mse_scaled"])
        report["best_epoch"] = {k: best[k] for k in ("epoch", "lr", "train", "val", "gap_mae")}
        report["grad"] = {
            "norm_mean_first_epoch": epochs[0]["grad_norm_mean"],
            "norm_mean_last_epoch": epochs[-1]["grad_norm_mean"],
            "norm_max": max(e["grad_norm_max"] for e in epochs),
            "clipped_fraction_mean": sum(e["clipped_fraction"] for e in epochs) / len(epochs),
        }
    return report


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_report(run: Path) -> None:
    (run / "report.json").write_text(json.dumps(build_report(run), indent=1) + "\n")
    sums = {p.name: digest(p) for p in sorted(run.iterdir()) if p.name != "checksums.json"}
    (run / "checksums.json").write_text(json.dumps(sums, indent=1) + "\n")
    print(f"wrote {run}/report.json and checksums.json")


def verify(run: Path) -> bool:
    sums = json.loads((run / "checksums.json").read_text())
    bad = [n for n, h in sums.items() if not (run / n).is_file() or digest(run / n) != h]
    print(f"{run}: {'OK' if not bad else 'MISMATCH ' + ', '.join(bad)}")
    return not bad


def extract(run: Path) -> None:
    print("epoch,step,lr,train_mse,val_mse,train_mae,val_mae,val_r2,grad_norm_mean,clipped_fraction")
    for e in events(run):
        if e["event"] == "epoch":
            print(",".join(str(v) for v in (
                e["epoch"], e["step"], e["lr"],
                e["train"]["mse_scaled"], e["val"]["mse_scaled"],
                e["train"]["mae"], e["val"]["mae"], e["val"]["r2"],
                e["grad_norm_mean"], e["clipped_fraction"],
            )))


def compare(runs: list[Path]) -> None:
    reports = [build_report(r) for r in runs]
    rows = [("run", [r["run"] for r in reports])]

    configs = [r["run_config"]["config"] for r in reports]
    for key in configs[0]:
        values = [c.get(key) for c in configs]
        # Always shown: the model is budget-limited, so metrics need these.
        differs = key != "objective" and len({json.dumps(v) for v in values}) > 1
        if key in ("epochs", "batch", "lr") or differs:
            shown = [f"{v:.4g}" if isinstance(v, float) else str(v) for v in values]
            rows.append((key, shown))

    def final(report, *path):
        value = report.get("final")
        for key in path:
            value = None if value is None else value[key]
        if value is None:
            return "-"
        return f"{value:.4g}" if isinstance(value, float) else str(value)

    rows.append(("best_epoch", [final(r, "best_epoch") for r in reports]))
    rows.append(("stop_reason", [final(r, "stop_reason") for r in reports]))
    for part in ("train", "val", "test"):
        for metric in ("mae", "r2", "rmse", "mape"):
            rows.append((f"{part}_{metric}", [
                final(r, part, metric) if metric != "r2" or not r.get("final")
                else f"{r['final'][part]['r2']:.8f}"
                for r in reports
            ]))
    for name in ("objective_met", "good_at_200_epochs"):
        rows.append((name, [final(r, "acceptance", name) for r in reports]))
    rows.append(("seconds", [f"{r['seconds']:.0f}" for r in reports]))

    widths = [max(len(row[1][i]) for row in rows) for i in range(len(reports))]
    for name, values in rows:
        print(f"{name:<20}" + "  ".join(v.rjust(w) for v, w in zip(values, widths)))


def main() -> None:
    if len(sys.argv) < 3 or sys.argv[1] not in ("report", "verify", "extract", "compare"):
        sys.exit(__doc__)
    command, runs = sys.argv[1], [Path(a) for a in sys.argv[2:]]
    if command == "report":
        for run in runs:
            write_report(run)
    elif command == "verify":
        if not all([verify(run) for run in runs]):
            sys.exit(1)
    elif command == "extract":
        extract(runs[0])
    else:
        compare(runs)


if __name__ == "__main__":
    main()
