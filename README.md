# ssl_imagenet: splits, data pipeline and shared eval

This is the first project artifact of the semi-supervised ImageNet project
(owner: Istrate Ioan-Vlad). It provides three things that the baseline and the
FixMatch runs both build on:

1. **Splits.** The dev split and the nested labelled subsets (0.1%, 1%, 10%) for
   three seeds, stored as file lists.
2. **Data pipeline.** Loaders with weak and strong augmentation for labelled and
   unlabelled images.
3. **Shared eval script.** Top-1 / top-5 accuracy, per-class and per-group error
   rates, and confidence intervals over seeds.

## Status on 2026-12-14

- The code is complete and its 87 tests pass. The FixMatch run and its plots
  (section 7) add 30 more, the supervised baseline (section 8) 5.
- Nothing has run on real ImageNet yet: it is not on disk. There are no real
  splits, no loader throughput and no accuracy numbers.
- The only real measurement is the model-only GPU speed, in `benchmarks/`.
  Its plot is the only plot of real data.
- `rehearsal/` holds the outputs and plots of a dry run on generated data.
  They show the output formats and must not go into the report.

## Setup

Install PyTorch with the CUDA build for your GPU from
<https://pytorch.org/get-started/locally/>, then:

```bash
pip install -r requirements.txt
```

Run the tests. They use a tiny generated dataset, so ImageNet is not needed:

```bash
python -m pytest
```

All commands below are run from this folder.

## 1. Create the splits (once)

ImageNet needs the usual layout: `train/<wnid>/*.JPEG`.

```bash
python -m ssl_imagenet.make_splits --train-root D:/imagenet/train --val-root D:/imagenet/val --out splits
```

If the validation images are in one flat folder (the Kaggle download), add the
label file:

```bash
python -m ssl_imagenet.make_splits --train-root D:/imagenet/train --val-root D:/imagenet/val --val-labels D:/imagenet/LOC_val_solution.csv --out splits
```

This writes:

| File | Content |
| --- | --- |
| `classes.txt` | One wnid per line. The line number is the class index (the standard ImageNet index). |
| `train.txt` | Every training image as `<path> <class index>`. |
| `dev.txt` | 10 labelled images per class, held out for model selection. The same for every seed. |
| `val.txt` | The official 50,000 validation images. Never used for tuning. |
| `seed{0,1,2}/labelled_{0.1,1,10}pct.txt` | The labelled subsets. |
| `manifest.json` | Settings, counts and the sha256 of every file. |

Properties, all checked by `--verify` below and by the tests:

- The subsets are nested: 0.1% is inside 1%, which is inside 10%.
- They are class-balanced: per-class counts differ by at most 1
  (1–2, 12–13 and 128–129 images per class).
- No labelled image is in the dev split.
- The unlabelled set is not stored. It is always `train − dev − labelled`.

The draw depends only on the file names, so anyone with the same ImageNet copy
gets the same lists bit for bit. Commit the `splits/` folder. `train.txt` is
about 45 MB; if that is too large for the repository, leave it out and let each
teammate rebuild it with `make_splits --force`. `git status` then shows no
change in the other files, which confirms the copies match.

`make_splits` refuses to overwrite existing splits without `--force`.

## 2. Use the loaders in a training script

```python
import itertools
from ssl_imagenet.loaders import DataConfig, build_loaders
from ssl_imagenet.evaluate import evaluate

cfg = DataConfig(
    train_root="D:/imagenet/train",
    val_root="D:/imagenet/val",
    splits_dir="splits",
    seed=0,            # 0, 1 or 2
    label_pct=1,       # 0.1, 1, 10, or 100 for the upper-bound run
    image_size=160,
    batch_size=64,     # labelled batch
    mu=5,              # unlabelled batch = mu * batch_size
    workers=16,
)
data = build_loaders(cfg)                      # FixMatch
# data = build_loaders(cfg, with_unlabelled=False)   # supervised-only baseline

for step, ((x, y), (u_weak, u_strong, hidden, index)) in enumerate(zip(data.labelled, data.unlabelled)):
    ...
    if step == total_steps:
        break

result = evaluate(model, data.dev, device, data.num_classes)
print(result.top1, result.top5)
```

What each loader yields:

| Loader | Batch | Notes |
| --- | --- | --- |
| `data.labelled` | `(images, labels)` | Infinite. Weak augmentation; set `strong_labelled=True` for the baseline. |
| `data.unlabelled` | `(weak, strong, hidden_labels, indices)` | Infinite. `mu * batch_size` images, two views each. |
| `data.dev` | `(images, labels)` | One pass, fixed order, eval transform. |
| `data.val` | `(images, labels)` | One pass. `None` if `val_root` is not set. |

Rules for the two training loaders:

- Both are infinite, so stop on a step count.
- `hidden_labels` are the true labels of the unlabelled images. Use them only to
  measure pseudo-label accuracy, never in a loss.
- `data.unlabelled.dataset.relative_path(i)` maps an index back to its file, for
  failure examples.

Other `DataConfig` settings:

| Setting | Default | Meaning |
| --- | --- | --- |
| `unlabelled_pct` | 100 | Share of the unlabelled set, for the budget ablation (10, 30, 100). The reduced sets are nested. |
| `min_scale` | 0.08 | Smallest random crop, as a share of the image area. |
| `randaugment_ops`, `randaugment_magnitude`, `cutout` | 2, 1.0, on | Strength of the strong augmentation. |
| `labelled_workers` | same as `workers` | The labelled loader does about `2 * mu` times less work than the unlabelled one, so 2–4 is enough in a FixMatch run. |
| `draft` | off | Decode JPEGs at reduced resolution. Faster; measure the effect with the benchmark first. |

Augmentations: weak is a random resized crop and a horizontal flip. Strong adds
RandAugment (2 random operations out of 14, each with a random magnitude) and
Cutout, as in FixMatch.

For pseudo-label quality during training, `ssl_imagenet.metrics.PseudoLabelMeter`
reports the share of images above the threshold, the accuracy of the
pseudo-labels that passed it, and the classes that received none.

## 3. Save checkpoints in the shared format

```python
from ssl_imagenet.checkpoint import save_checkpoint

save_checkpoint(
    "runs/fixmatch_1pct_seed0/last.pt", model,
    arch="resnet50", num_classes=1000, step=step,
    meta={"method": "fixmatch", "seed": 0, "label_pct": 1.0},
    ema_model=ema_model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
)
```

- `arch` is a torchvision model name, so the eval script can rebuild the model.
- `meta` must hold `method`, `seed` and `label_pct`. The eval script copies them
  into its results and the seed aggregation groups by them.
- The file is written under a temporary name and then renamed, so an
  interrupted save cannot damage the previous checkpoint.
- `load_checkpoint(path)` returns the dictionary for resuming.

## 4. Evaluate a checkpoint

```bash
python -m ssl_imagenet.evaluate --checkpoint runs/fixmatch_1pct_seed0/last.pt --splits splits --split val --val-root D:/imagenet/val --out results/fixmatch_1pct_seed0_val.json --per-class-csv results/fixmatch_1pct_seed0_val_classes.csv
```

Use `--split dev --train-root D:/imagenet/train` for model selection. The EMA
weights are used when the checkpoint has them; `--no-ema` selects the raw
weights. Pass the `--image-size` that the model was trained with.

The JSON result holds:

- top-1 and top-5 accuracy, each with a 95% Wilson interval;
- the error rate of each group of related classes (dog, bird, vehicle, ...),
  and the share of the group's images that are taken for another class of the
  same group, such as one dog breed for another;
- the 20 worst classes and the 20 most frequent confusions.

The CSV holds the top-1 and top-5 error rate of every class.

The 32 class groups come from the WordNet hierarchy and are stored in
`ssl_imagenet/data/imagenet_groups.csv`. To change them, edit
`tools/make_groups_from_wordnet.py` and run it again, or pass your own
`wnid,group` file with `--groups`.

## 5. The numbers this artifact reports

| Number | Command | Output |
| --- | --- | --- |
| Class balance of each split | `python -m ssl_imagenet.split_report --splits splits --verify --out results/class_balance.json` | Table and JSON: images, per-class min / median / max, empty classes, unlabelled count |
| Loader throughput | `python -m ssl_imagenet.bench_loader --train-root D:/imagenet/train --splits splits --workers 8 16 24 --out results/loader_throughput.json` | Images/s of the labelled, unlabelled and dev loaders for each worker count |
| Confidence intervals over seeds | `python -m ssl_imagenet.aggregate_seeds results/*_val.json --compare fixmatch supervised --out results/summary.json` | Mean and 95% interval per method and label fraction; paired difference between two methods |

`aggregate_seeds` uses a Student-t interval over the seeds of the labelled
subset. With three seeds the interval is wide (the critical value is 4.30), so
`--compare` reports the paired difference on shared seeds, which is the right
test when two results are close.

## 6. Plots

`plot_results` draws a figure from each result file. It needs matplotlib.

| Plot | Command | Reads the output of |
| --- | --- | --- |
| Class balance of the labelled subsets | `python -m ssl_imagenet.plot_results class-balance results/class_balance.json --out plots/class_balance.png` | `split_report --out` |
| Loader throughput by worker count | `python -m ssl_imagenet.plot_results loader results/loader_throughput.json --out plots/loader_throughput.png` | `bench_loader --out` |
| Mean and interval over seeds | `python -m ssl_imagenet.plot_results seeds results/summary.json --out plots/seeds_top1.png` | `aggregate_seeds --out` |
| Error of each group of classes | `python -m ssl_imagenet.plot_results groups results/fixmatch_1pct_seed0_val.json --out plots/groups.png` | `evaluate --out` |
| Model-only GPU speed | `python -m ssl_imagenet.plot_results gpu benchmarks/gpu_speed.json --out plots/gpu_speed.png` | `tools/gpu_speed.py --out` |

- The extension of `--out` picks the format: `.png`, `.pdf` or `.svg`.
- `--note "..."` adds a bold line under the title.
- `seeds` also takes `--metric top5`, `--split dev` and `--methods a b`.
- A method keeps its colour in every plot: `supervised` is blue, `fixmatch`
  is orange. Other methods take the next colours in name order.
- The `groups` plot splits each error into "wrong class, same group" and
  "wrong group".

## 7. Train FixMatch (owner: Ratel Alexandre)

`ssl_imagenet.train_fixmatch` is the pseudo-labelling run. It uses the loaders
above and writes checkpoints in the shared format, so `evaluate` and
`aggregate_seeds` read them unchanged.

```bash
python -m ssl_imagenet.train_fixmatch --train-root D:/imagenet/train --splits splits --seed 0 --label-pct 1 --steps 100000 --out runs/fixmatch_1pct_seed0
```

Each step: labelled cross-entropy, plus cross-entropy on the strong view of
every unlabelled image whose weak view is predicted above `--threshold`
(default 0.95). The unlabelled term is averaged over the whole unlabelled
batch, as in the paper. Dev evaluations and `best_dev.pt` use an EMA of the
weights (decay 0.999, with a warm-up for the first steps).

The planned delta-steps and the budget ablation are flags. Give each variant
its own `--method`, because that is the name `evaluate` and `aggregate_seeds`
group results by:

| Change | Flags |
| --- | --- |
| 1. Threshold 0.95 → 0.7 | `--threshold 0.7 --method fixmatch_t07` |
| 2. Distribution alignment to uniform | `--dist-align --method fixmatch_da` |
| 3. Labelled-only warm-up | `--warmup-steps 5000 [--ramp-steps 5000] --method fixmatch_warmup` |
| Budget ablation | `--unlabelled-pct 10` / `30` / `100` |

What the run folder holds:

| File | Content |
| --- | --- |
| `last.pt`, `best_dev.pt` | Checkpoints (EMA weights, optimiser and the rest of the training state). `best_dev.pt` has the best dev top-1. |
| `train_log.jsonl` | Every `--log-every` steps: losses, learning rate, current `lambda_u`, images/s, share of unlabelled images above the threshold, pseudo-label accuracy, classes without pseudo-labels |
| `eval_log.jsonl` | Every `--eval-every` steps: dev top-1 / top-5 of the EMA and the raw weights, pseudo-label stats over the interval |
| `pseudo_per_class.jsonl` | Pseudo-labels selected and correct for each class, per eval interval (for delta-step 2) |
| `failures.jsonl` | The most confident wrong pseudo-labels of each interval, with image paths |
| `config.json`, `summary.json` | Settings, steps done, wall time |

Hidden labels feed these logs only, never the loss. Pseudo-label stats are
measured on the labels actually used, after distribution alignment when it is
on.

Other settings:

- By default the weak views go through a separate no-gradient forward pass,
  which uses about half the GPU memory of the paper's single pass over
  labelled + weak + strong. `--joint-forward` gives the paper's version.
- `--max-hours` stops and saves after a wall-time budget, to match GPU-hours
  with the baseline. `--resume runs/<run>/last.pt` continues a run. The
  samplers are reseeded on resume, so a resumed run is not identical to an
  uninterrupted one.
- Optimiser: SGD with Nesterov momentum 0.9, `--lr 0.1`,
  `--weight-decay 3e-4` (not on biases and BatchNorm), FixMatch cosine decay
  `cos(7πk/16K)`, optional `--lr-warmup-steps`. Mixed precision on CUDA.
  The learning rate is a starting point: tune it on the dev split.
- `--device auto` picks CUDA, then Apple MPS, then CPU.

Plots and a table of the runs, read from their folders (`--note` adds a bold
line under the title):

| Output | Command |
| --- | --- |
| Share above threshold, pseudo-label accuracy and dev top-1 against the step | `python -m ssl_imagenet.plot_fixmatch training runs/fixmatch_1pct_seed0 runs/fixmatch_t07_1pct_seed0 --out plots/training.png` |
| Spread of the pseudo-labels over the classes, per-class accuracy | `python -m ssl_imagenet.plot_fixmatch per-class runs/fixmatch_1pct_seed0 runs/fixmatch_da_1pct_seed0 --out plots/per_class.png` |
| Budget ablation: top-1 against the unlabelled share | `python -m ssl_imagenet.plot_fixmatch budget runs/fixmatch_1pct_u*_seed* --results results/*_val.json --out plots/budget.png` |
| Most confident wrong pseudo-labels, with images | `python -m ssl_imagenet.plot_fixmatch failures runs/fixmatch_1pct_seed0 --train-root D:/imagenet/train --splits splits --out plots/failures.png` |
| Markdown table, one row per run | `python -m ssl_imagenet.plot_fixmatch report runs/* --out results/fixmatch_runs.md` |

`budget` takes the top-1 of an `evaluate` result whose checkpoint is in the
run folder, and otherwise the best dev top-1 of the run; its subtitle says
which.

Try it on the generated data (about 1.5 minutes on an Apple M-series GPU):

```bash
python -m ssl_imagenet.train_fixmatch --train-root fake_imagenet/train --splits fake_imagenet/splits --label-pct 5 --image-size 64 --batch-size 16 --mu 3 --workers 4 --arch resnet18 --steps 300 --lr 0.03 --threshold 0.7 --out runs/fixmatch_smoke
```

## 8. Train the supervised baseline and the upper bound

`ssl_imagenet.train_supervised` trains on labelled images only. The network,
optimiser, schedule, EMA and dev evaluation are those of `train_fixmatch`, so
the unlabelled images are the only difference in the comparison.

```bash
python -m ssl_imagenet.train_supervised --train-root D:/imagenet/train --splits splits --seed 0 --label-pct 1 --match-fixmatch-steps 100000 --out runs/supervised_1pct_seed0
```

```bash
python -m ssl_imagenet.train_supervised --train-root D:/imagenet/train --splits splits --seed 0 --label-pct 100 --match-fixmatch-steps 100000 --out runs/supervised_100pct_seed0
```

- `--label-pct 100` is the upper bound: every training image outside the dev
  split, with its label.
- `--match-fixmatch-steps N` picks the steps that cost as much GPU time as `N`
  FixMatch steps. A forward pass without gradients counts as 1/3 of a training
  pass, from the GPU numbers below (2,000 and 6,000 images/s). Pass
  `--fixmatch-batch-size` and `--fixmatch-mu` when they are not 64 and 5.
- Labelled images get the strong augmentation. `--weak-aug` turns it off.
- `--max-hours`, `--resume` and the run folder work as in section 7, without
  the pseudo-label files.

After `evaluate` on both methods, compare them on shared seeds:

```bash
python -m ssl_imagenet.aggregate_seeds results/*_val.json --compare fixmatch supervised --out results/summary.json
```

## GPU reference numbers

Model only, no data loading: ResNet-50 on synthetic batches, measured on
2026-12-14 on one RTX 4080 SUPER (16 GB) with PyTorch 2.15.0 + CUDA 13.2 on
Windows, with no other program using the GPU.

| Setting | Images/s | Peak GPU memory |
| --- | ---: | ---: |
| Training, 160 px, batch 128, mixed precision | 2,000 | 3.3 GB |
| Training, 160 px, batch 256, mixed precision | 1,870 | 7.7 GB |
| Training, 224 px, batch 128, mixed precision | 970 | 6.9 GB |
| Training, 160 px, batch 128, full precision | 1,040 | 8.0 GB |
| Training, 160 px, batch 128, mixed precision, `channels_last` | 400 | 3.3 GB |
| Eval, 160 px, batch 256, mixed precision | 6,000 | 0.8 GB |

- The data loaders must deliver about 2,000 images/s for a supervised run at
  160 px, or they are the bottleneck. Compare with the `bench_loader` result.
- On this setup `channels_last` made training 5 times slower. Do not enable it
  without measuring.
- Close games and other GPU programs before a run. With one running, the same
  test gave 70 to 400 images/s.

The full record is in `benchmarks/gpu_speed_2026-12-14.json`. To measure
again:

```bash
python tools/gpu_speed.py --out benchmarks/gpu_speed.json
```

## Try everything without ImageNet

```bash
python -m ssl_imagenet.fake --out fake_imagenet --classes 20 --train-per-class 60
```

```bash
python -m ssl_imagenet.make_splits --train-root fake_imagenet/train --val-root fake_imagenet/val --out fake_imagenet/splits --label-pcts 1 5 20 --dev-per-class 5
```

## Layout

| Path | Content |
| --- | --- |
| `ssl_imagenet/splits.py` | Drawing, writing, reading and verifying the splits |
| `ssl_imagenet/transforms.py` | Weak, strong (RandAugment + Cutout) and eval transforms |
| `ssl_imagenet/datasets.py`, `loaders.py` | Datasets and the loaders of a run |
| `ssl_imagenet/metrics.py`, `stats.py` | Accuracy counters, pseudo-label meter, confidence intervals |
| `ssl_imagenet/checkpoint.py` | The shared checkpoint format |
| `ssl_imagenet/evaluate.py` | `evaluate()` and the eval command |
| `ssl_imagenet/fixmatch.py` | FixMatch loss, pseudo-labels, distribution alignment, EMA, schedule |
| `ssl_imagenet/train_fixmatch.py` | The FixMatch training command |
| `ssl_imagenet/train_supervised.py` | The supervised baseline and upper-bound training command |
| `ssl_imagenet/plot_fixmatch.py` | Plots and a table of FixMatch run folders |
| `ssl_imagenet/make_splits.py`, `split_report.py`, `bench_loader.py`, `aggregate_seeds.py`, `fake.py` | Commands |
| `ssl_imagenet/plot_results.py` | Plots of the result files |
| `tests/` | 122 tests on a generated dataset |
| `tools/gpu_speed.py` | Model-only GPU speed test |
| `tools/make_groups_from_wordnet.py` | Rebuilds the class groups file |
| `benchmarks/` | GPU speed measured on 2026-12-14, with its plot |
| `rehearsal/` | Outputs, plots and scripts of the dry run on generated data |
| `docs/` | The project proposal |
