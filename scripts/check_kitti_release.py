"""Fail a civilian KITTI release gate on incomplete or out-of-policy evidence."""

import argparse
import json
import math
from pathlib import Path

# Verified from the official KITTI odometry ground-truth pose archive.
# See https://www.cvlibs.net/datasets/kitti/eval_odometry.php.
FULL_FRAME_COUNTS = {"00": 4541, "01": 1101, "02": 4661}
SEQUENCES = tuple(FULL_FRAME_COUNTS)
POLICY = {
    "ate_rmse_m": (25.0, "at most"),
    "rpe_translation_rmse_m": (5.0, "at most"),
    "rpe_rotation_rmse_deg": (5.0, "at most"),
    "tracking_success_rate": (0.90, "at least"),
    "p95_frame_time_ms": (250.0, "at most"),
}
MIN_POSE_COVERAGE = 0.90


def finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def evaluate(summary, manifest):
    errors = []
    if summary.get("sequences_requested") != list(SEQUENCES):
        errors.append("Expected the full release suite: 00 01 02")
    if "frame_limit" not in summary or summary["frame_limit"] is not None:
        errors.append("Release evidence must record an uncapped frame run")
    if summary.get("ablation_flags") != []:
        errors.append("Release evidence must use the default (non-ablation) configuration")
    raw_rows = summary.get("results")
    counts = manifest.get("sequences")
    if not isinstance(raw_rows, list) or not isinstance(counts, dict):
        return errors + ["Invalid benchmark results or dataset manifest"]
    rows = {}
    for row in raw_rows:
        seq = row.get("sequence") if isinstance(row, dict) else None
        if seq not in SEQUENCES or seq in rows:
            errors.append("Unexpected or duplicate sequence result")
        else:
            rows[seq] = row
    for seq in SEQUENCES:
        row = rows.get(seq, {})
        metadata = counts.get(seq, {})
        if row.get("completed") is not True:
            errors.append(f"{seq}: benchmark incomplete")
            continue
        total = metadata.get("ground_truth_pose_lines") if isinstance(metadata, dict) else None
        images = metadata.get("image_count") if isinstance(metadata, dict) else None
        samples = row.get("samples")
        first, last = row.get("first_aligned_frame_id"), row.get("last_aligned_frame_id")
        if (
            type(total) is not int or total != FULL_FRAME_COUNTS[seq]
            or type(images) is not int or images != total
            or metadata.get("calibration_present") is not True
            or type(samples) is not int or not 2 <= samples <= total
            or type(first) is not int or type(last) is not int or not 0 <= first < last < total
            or samples > last - first + 1
            or samples / total < MIN_POSE_COVERAGE
        ):
            errors.append(f"{seq}: incomplete or inconsistent trajectory coverage")
        for metric, (bound, direction) in POLICY.items():
            value = row.get(metric)
            if not finite(value) or value < 0 or (metric == "tracking_success_rate" and value > 1):
                errors.append(f"{seq}: missing or invalid {metric}")
            elif (direction == "at most" and value > bound) or (direction == "at least" and value < bound):
                errors.append(f"{seq}: {metric}={value:.4g}, expected {direction} {bound:g}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="Write machine-readable verdict and diagnostics")
    args = parser.parse_args()
    try:
        summary, manifest = (
            json.loads(path.read_text(encoding="utf-8")) for path in (args.summary, args.dataset_manifest)
        )
        if not isinstance(summary, dict) or not isinstance(manifest, dict):
            raise ValueError("Expected two JSON objects")
        errors = evaluate(summary, manifest)
    except (ValueError, OSError) as exc:
        errors = [f"Could not read benchmark evidence: {exc}"]
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "passed": not errors, "errors": errors, "sequences": list(SEQUENCES),
            "minimum_pose_coverage": MIN_POSE_COVERAGE,
            "official_frame_counts": FULL_FRAME_COUNTS,
            "policy": {name: {"bound": bound, "direction": direction}
                       for name, (bound, direction) in POLICY.items()},
        }, indent=2) + "\n", encoding="utf-8")
    if errors:
        print("\n".join(errors))
        return 1
    print("All civilian KITTI release checks passed for sequences 00, 01, and 02.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
