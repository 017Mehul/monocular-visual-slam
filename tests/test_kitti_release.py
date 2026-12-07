from scripts.check_kitti_release import FULL_FRAME_COUNTS, SEQUENCES, evaluate


def evidence():
    summary = {
        "sequences_requested": list(SEQUENCES), "frame_limit": None, "ablation_flags": [],
        "results": [
            {"sequence": seq, "completed": True, "samples": FULL_FRAME_COUNTS[seq] - 3, "first_aligned_frame_id": 0,
             "last_aligned_frame_id": FULL_FRAME_COUNTS[seq] - 1, "ate_rmse_m": 25, "rpe_translation_rmse_m": 5,
             "rpe_rotation_rmse_deg": 5, "tracking_success_rate": 0.9, "p95_frame_time_ms": 250}
            for seq in SEQUENCES
        ],
    }
    manifest = {
        "sequences": {seq: {"image_count": FULL_FRAME_COUNTS[seq],
                            "ground_truth_pose_lines": FULL_FRAME_COUNTS[seq], "calibration_present": True}
                      for seq in SEQUENCES},
    }
    return summary, manifest


def test_policy_boundaries_pass_for_complete_evidence():
    assert not evaluate(*evidence())


def test_failed_ate_overrides_a_misleading_success_flag():
    summary, manifest = evidence()
    for row, ate in zip(summary["results"], (98.36, 99.35, 284.05)):
        row.update(ate_rmse_m=ate, accuracy_passed=True)
    errors = evaluate(summary, manifest)
    assert len(errors) == 3
    assert all("ate_rmse_m" in error for error in errors)


def test_capped_duplicate_sparse_or_invalid_evidence_fails_closed():
    summary, manifest = evidence()
    summary["frame_limit"] = 20
    summary["ablation_flags"] = ["enable_map_pnp"]
    summary["results"][0].update(samples=3, tracking_success_rate=float("nan"))
    summary["results"].append(summary["results"][0])
    errors = evaluate(summary, manifest)
    assert len(errors) == 5


def test_gate_writes_report_when_input_evidence_is_missing(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "check_kitti_release.py"
    report = tmp_path / "outputs" / "gate.json"
    result = subprocess.run([
        sys.executable, str(script), "--summary", str(tmp_path / "missing.json"),
        "--dataset-manifest", str(tmp_path / "manifest.json"), "--report", str(report),
    ], capture_output=True, text=True, timeout=15)
    assert result.returncode == 1
    verdict = json.loads(report.read_text(encoding="utf-8"))
    assert verdict["passed"] is False
    assert verdict["sequences"] == list(SEQUENCES)
    assert "Could not read benchmark evidence" in verdict["errors"][0]


def test_gate_rejects_overflowing_metrics():
    summary, manifest = evidence()
    summary["results"][0]["ate_rmse_m"] = 10 ** 400
    assert evaluate(summary, manifest) == ["00: missing or invalid ate_rmse_m"]


def test_partial_locally_matching_dataset_is_rejected():
    summary, manifest = evidence()
    manifest["sequences"]["00"].update(image_count=100, ground_truth_pose_lines=100)
    summary["results"][0].update(samples=100, last_aligned_frame_id=99)
    assert evaluate(summary, manifest) == [
        "00: incomplete or inconsistent trajectory coverage",
    ]
