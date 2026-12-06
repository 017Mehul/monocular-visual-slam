"""Generate a report from retained, civilian KITTI ablation artifacts."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


METRICS = (
    ("ate_rmse_m", "ATE (m)", False),
    ("rpe_translation_rmse_m", "RPE (m)", False),
    ("rpe_rotation_rmse_deg", "RPE (deg)", False),
    ("tracking_success_rate", "Tracking fraction", True),
    ("p95_frame_time_ms", "P95 (ms)", False),
)
WINDOW = ("frames_processed", "first_aligned_frame_id", "last_aligned_frame_id")


def load_report(path: Path) -> dict:
    """Read one summary and reject ambiguous sequence identifiers."""
    summary = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError(f"{path}: invalid benchmark summary")
    rows = summary.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: no benchmark results")
    result = {}
    for row in rows:
        sequence = str(row.get("sequence", "")) if isinstance(row, dict) else ""
        if len(sequence) != 2 or not sequence.isascii() or not sequence.isdigit() or sequence in result:
            raise ValueError(f"{path}: invalid or duplicate KITTI sequence")
        result[sequence] = row
    return result


def number(row: dict, metric: str) -> float | None:
    value = row.get(metric)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def comparable(reference: dict, candidate: dict) -> bool:
    """Compare only completed runs over the same frame window."""
    return all(row.get("completed") is True for row in (reference, candidate)) and all(
        isinstance(reference.get(key), int) and candidate.get(key) == reference[key] for key in WINDOW
    )


def summarize(reference: dict, variants: dict) -> dict:
    output = []
    for name, rows in variants.items():
        for sequence in sorted(reference.keys() | rows.keys()):
            base, trial = reference.get(sequence, {}), rows.get(sequence, {})
            aligned = comparable(base, trial)
            deltas = {}
            for key, _, _ in METRICS:
                before, after = number(base, key), number(trial, key)
                deltas[key] = after - before if aligned and before is not None and after is not None else None
            output.append({
                "variant": name, "sequence": sequence, "comparable_window": aligned,
                "baseline_status": base.get("status"), "variant_status": trial.get("status"),
                "baseline_accuracy_passed": base.get("accuracy_passed"),
                "variant_accuracy_passed": trial.get("accuracy_passed"),
                "sample_count": [base.get("samples"), trial.get("samples")],
                "baseline": {key: number(base, key) for key, _, _ in METRICS},
                "variant_metrics": {key: number(trial, key) for key, _, _ in METRICS},
                "delta_variant_minus_baseline": deltas,
            })
    return {"schema_version": 1, "rows": output}


def markdown(report: dict) -> str:
    lines = [
        "# KITTI ablation comparison", "",
        "Deltas are variant minus baseline. Blank deltas mean a metric was missing or the frame windows did not match.",
        "Matching windows can still contain different tracked frames; aligned pose sample counts are shown separately.",
        "Lower is better except for tracking. A blank gate status is not a pass.", "",
        "| Variant | Sequence | Gate (base/variant) | Samples (base/variant) | " +
        " | ".join("Δ " + label for _, label, _ in METRICS) + " |",
        "|---|---|---|---|" + "---:|" * len(METRICS),
    ]
    def gate(value):
        return "pass" if value is True else "fail" if value is False else "—"

    for row in report["rows"]:
        delta = row["delta_variant_minus_baseline"]
        values = ["—" if delta[key] is None else f"{delta[key]:+.3f}" for key, _, _ in METRICS]
        samples = "/".join(str(value) if value is not None else "—" for value in row["sample_count"])
        states = gate(row["baseline_accuracy_passed"]) + "/" + gate(row["variant_accuracy_passed"])
        lines.append("| " + " | ".join([row["variant"], row["sequence"], states, samples, *values]) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--variant", action="append", required=True, metavar="NAME=SUMMARY_JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        baseline, variants = load_report(args.baseline), {}
        for entry in args.variant:
            name, separator, path = entry.partition("=")
            if not separator or not name or not path or name in variants or not name.replace("-", "").replace("_", "").isalnum():
                raise ValueError(f"invalid or duplicate variant name: {name}")
            variants[name] = load_report(Path(path))
        report = summarize(baseline, variants)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (args.output_dir / "comparison.md").write_text(markdown(report), encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
