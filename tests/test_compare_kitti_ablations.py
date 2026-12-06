from scripts.compare_kitti_ablations import markdown, summarize


def run(ate, frames=100, samples=95, gate=False):
    return {
        "completed": True, "status": "ACCURACY_FAILED", "accuracy_passed": gate,
        "frames_processed": frames, "first_aligned_frame_id": 0, "last_aligned_frame_id": frames,
        "samples": samples, "ate_rmse_m": ate,
    }


def test_comparison_retains_failed_gate_and_sample_support():
    report = summarize({"00": run(32)}, {"no_loop": {"00": run(27, samples=89)}})
    row = report["rows"][0]
    assert row["comparable_window"] is True
    assert row["sample_count"] == [95, 89]
    assert row["delta_variant_minus_baseline"]["ate_rmse_m"] == -5
    assert row["delta_variant_minus_baseline"]["tracking_success_rate"] is None
    assert "fail/fail" in markdown(report)


def test_differing_windows_and_missing_sequences_do_not_get_deltas():
    output = summarize({"00": run(24, gate=True), "01": run(30)}, {"trial": {"00": run(15, frames=40)}})
    assert [r["sequence"] for r in output["rows"]] == ["00", "01"]
    for row in output["rows"]:
        assert row["comparable_window"] is False
        assert all(value is None for value in row["delta_variant_minus_baseline"].values())
