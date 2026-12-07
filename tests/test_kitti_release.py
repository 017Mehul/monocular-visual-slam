from scripts.check_kitti_release import SEQUENCES, evaluate


def evidence():
    summary = {
        "sequences_requested": list(SEQUENCES), "frame_limit": None, "ablation_flags": [],
        "results": [
            {"sequence": seq, "completed": True, "samples": 97, "first_aligned_frame_id": 0,
             "last_aligned_frame_id": 99, "ate_rmse_m": 25, "rpe_translation_rmse_m": 5,
             "rpe_rotation_rmse_deg": 5, "tracking_success_rate": 0.9, "p95_frame_time_ms": 250}
            for seq in SEQUENCES
        ],
    }
    manifest = {
        "sequences": {seq: {"image_count": 100, "ground_truth_pose_lines": 100, "calibration_present": True}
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
