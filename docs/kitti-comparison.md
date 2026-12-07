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

## Release acceptance

The full KITTI workflow uses `scripts/check_kitti_release.py` to recompute
acceptance from the numeric results and the sequence dataset manifest. It
requires uncapped, non-ablation runs on 00/01/02 with at least 90% pose coverage
on every complete calibrated sequence. Limit values are unchanged: 25 m ATE,
5 m translation RPE, 5° rotation RPE, 90% tracking and 250 ms P95 latency.
Missing, non-finite, or incomplete evidence fails the gate; merely completing
a process or setting an embedded pass flag is not enough. No release-ready
accuracy claim follows from a unit test or a synthetic report.
