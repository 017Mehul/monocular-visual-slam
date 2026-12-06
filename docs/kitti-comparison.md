# Compare KITTI ablation runs

Use benchmark summaries from the **same** dataset/version, sequence, frame limits, and machine for timing comparisons. Change one setting per variant if you want to attribute the observed difference to that setting. For example, after retaining the default, no-loop, and map-PnP runs:

```sh
python scripts/compare_kitti_ablations.py \
  --baseline outputs/kitti_benchmark/benchmark_summary.json \
  --variant no_loop=outputs/kitti_ablation_no_loop/benchmark_summary.json \
  --variant map_pnp=outputs/kitti_ablation_map_pnp_enabled/benchmark_summary.json \
  --output-dir outputs/kitti_comparison
```

The command produces Markdown and machine-readable JSON. The report does not rerun SLAM, change any thresholds, or turn a failed accuracy gate into a pass. It suppresses deltas for mismatched or incomplete frame windows, and lists pose sample counts because equal windows can still contain different tracked frames. Inspect the per-frame CSV trajectories and timings for the reported sequences to diagnose failure cases.
