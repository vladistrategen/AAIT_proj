# Benchmarks

| File | Content |
| --- | --- |
| `gpu_speed_2026-12-14.json` | Model-only throughput of ResNet-50 on one RTX 4080 SUPER, with no other program using the GPU |
| `gpu_speed_2026-12-14.png` | Its plot, from `python -m ssl_imagenet.plot_results gpu benchmarks/gpu_speed_2026-12-14.json --out benchmarks/gpu_speed_2026-12-14.png` |

The numbers in `gpu_speed_2026-12-14.json` were read from the console of two
runs on 2026-12-14 and entered by hand, before `tools/gpu_speed.py` existed in
its current form. To get a file written by the script itself, close every
other GPU program and run:

```bash
python tools/gpu_speed.py --out benchmarks/gpu_speed.json
```

The script warns when the GPU is already busy and records that in the file
(`gpu_busy_at_start`). A result with that flag set is not a speed measurement.

Still missing here, because ImageNet is not on disk yet: the loader throughput
(`python -m ssl_imagenet.bench_loader ...`, see the main README).
