"""Rehearsal: train a ResNet-18 for 40 steps on the generated data and save a checkpoint for each of 3 seeds.

    python rehearsal/train_smoke.py fake_imagenet fake_imagenet/splits runs

Runs on the CPU. It exists to exercise both training loaders, the pseudo-label
meter, evaluate() and the checkpoint format, not to train a useful model.
"""
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the project root, for ssl_imagenet

from ssl_imagenet.checkpoint import build_model, save_checkpoint
from ssl_imagenet.evaluate import evaluate
from ssl_imagenet.loaders import DataConfig, build_loaders
from ssl_imagenet.metrics import PseudoLabelMeter


def main(data_root: str, splits: str, out: str) -> None:
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        cfg = DataConfig(train_root=f"{data_root}/train", splits_dir=splits, seed=seed, label_pct=20,
                         image_size=64, batch_size=32, mu=2, eval_batch_size=64, workers=4, pin_memory=False)
        data = build_loaders(cfg)
        model = build_model("resnet18", data.num_classes)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        meter = PseudoLabelMeter(data.num_classes, threshold=0.7)
        model.train()
        for step, ((x, y), (weak, strong, hidden, index)) in enumerate(itertools.islice(zip(data.labelled, data.unlabelled), 40)):
            loss = torch.nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                max_probs, pseudo = model(weak).softmax(dim=1).max(dim=1)
            meter.update(max_probs, pseudo, hidden)
        dev = evaluate(model, data.dev, "cpu", data.num_classes)
        print(f"seed {seed}: dev top-1 {dev.top1:.3f} | pseudo-labels {meter.summary()}")
        save_checkpoint(f"{out}/supervised_20pct_seed{seed}/last.pt", model, arch="resnet18",
                        num_classes=data.num_classes, step=40,
                        meta={"method": "supervised", "seed": seed, "label_pct": 20.0}, optimizer=optimizer)


if __name__ == "__main__":
    main(*sys.argv[1:4])
