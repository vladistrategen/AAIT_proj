# Rehearsal on generated data (not ImageNet)

Everything in this folder comes from a dry run on 2026-12-14 on a generated
dataset: 20 classes, 60 training and 5 validation images per class, each a
small colour-block JPEG. It shows that every command runs end to end and what
its output looks like.

**None of these numbers say anything about ImageNet.** Do not put them in the
report.

## What is here

| Path | Produced by | Content |
| --- | --- | --- |
| `splits/` | `make_splits` | The splits of the generated dataset. A small example of the file format. |
| `outputs/class_balance.json`, `class_balance_table.md` | `split_report` | Class balance of each split |
| `outputs/throughput.json` | `bench_loader` | Loader throughput with 0 and 4 workers |
| `outputs/supervised_20pct_seed{0,1,2}_val.json` and `_classes.csv` | `evaluate` | Eval of a ResNet-18 trained for 40 steps, one per seed |
| `outputs/summary.json`, `seed_summary_table.md` | `aggregate_seeds` | Mean and 95% interval over the three seeds |
| `outputs/gpu_check_cuda.json`, `gpu_check_cpu.json` | `evaluate` | One ResNet-50 checkpoint evaluated on the GPU and on the CPU |
| `plots/class_balance.png`, `loader_throughput.png`, `seeds_top1.png` | `plot_results` | Plots of the files above. Each carries the line "Dry run on generated data, not ImageNet." |
| `train_smoke.py`, `gpu_check.py` | | The two scripts that trained the checkpoints |

Paths inside the result files start with `<temp>`. That stands for the
temporary folder the rehearsal ran in.

Not saved: the checkpoints (437 MB) and the generated images (11 MB). The
commands below rebuild both.

## What it showed

| Check | Result |
| --- | --- |
| Splits verify (nested, balanced, disjoint from dev, checksums) | Passed |
| Three seeds, validation top-1 | 47%, 34%, 42%; mean 41.00 +/- 16.29 |
| Same checkpoint on `cuda` and on `cpu` | Identical: top-1 5.00%, top-5 26.00% |
| Mixed-precision training step fed by both loaders, on the GPU | Ran; peak GPU memory 5.1 GB |

Three things to know when reading the files:

- `throughput.json` was written before a fix to the benchmark's warm-up. Its
  dev number with 4 workers (54 images/s) is mostly worker start-up time. On a
  dataset this small that number stays unreliable even with the fix.
- The GPU check ran while a game was using the GPU, so it says nothing about
  speed. The speed numbers are in `../benchmarks/`.
- The splits are reproducible bit for bit: one rerun of the commands below gave
  identical split files. The accuracies are not. The same rerun, with a
  different PyTorch build, gave 21%, 44% and 31%. After 40 training steps that
  spread is expected.

## Run it again

From the project root:

```bash
python -m ssl_imagenet.fake --out fake_imagenet --classes 20 --train-per-class 60 --val-per-class 5 --flat-val
```

```bash
python -m ssl_imagenet.make_splits --train-root fake_imagenet/train --val-root fake_imagenet/val --val-labels fake_imagenet/LOC_val_solution.csv --out fake_imagenet/splits --label-pcts 1 5 20 --dev-per-class 5
```

```bash
python -m ssl_imagenet.split_report --splits fake_imagenet/splits --verify --out results/class_balance.json
```

```bash
python -m ssl_imagenet.bench_loader --train-root fake_imagenet/train --splits fake_imagenet/splits --label-pct 5 --image-size 64 --batch-size 16 --mu 3 --eval-batch-size 32 --workers 0 4 --batches 10 --out results/throughput.json
```

```bash
python rehearsal/train_smoke.py fake_imagenet fake_imagenet/splits runs
```

Then, for seed 0, 1 and 2:

```bash
python -m ssl_imagenet.evaluate --checkpoint runs/supervised_20pct_seed0/last.pt --splits fake_imagenet/splits --split val --val-root fake_imagenet/val --image-size 64 --workers 2 --out results/supervised_20pct_seed0_val.json --per-class-csv results/supervised_20pct_seed0_val_classes.csv
```

```bash
python -m ssl_imagenet.aggregate_seeds "results/supervised_20pct_seed*_val.json" --out results/summary.json
```

These commands were run once more as written and all completed.
`fake_imagenet/`, `runs/` and `results/` are in `.gitignore`.

The GPU check (needs a CUDA device):

```bash
python rehearsal/gpu_check.py fake_imagenet fake_imagenet/splits runs
```
