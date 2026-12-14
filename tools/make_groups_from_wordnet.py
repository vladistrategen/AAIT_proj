"""Build ``ssl_imagenet/data/imagenet_groups.csv`` from the WordNet hierarchy.

The result is committed, so this only has to run again to change the groups.
It needs ``nltk`` and its WordNet corpus (``python -m nltk.downloader wordnet``):

    python tools/make_groups_from_wordnet.py --classes splits/classes.txt \
        --out ssl_imagenet/data/imagenet_groups.csv

An ImageNet class name such as ``n02085620`` is the letter ``n`` followed by a
WordNet 3.0 noun offset. Each class goes to the first group in ``GROUPS`` that
has one of its synsets among the ancestors of the class, so the more specific
groups come first.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from nltk.corpus import wordnet as wn

# (group name, WordNet synsets). Order matters: the first match wins.
GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("dog", ("dog.n.01",)),
    ("wild canine", ("canine.n.02",)),
    ("cat", ("feline.n.01",)),
    ("primate", ("primate.n.02",)),
    ("other mammal", ("mammal.n.01",)),
    ("bird", ("bird.n.01",)),
    ("reptile", ("reptile.n.01",)),
    ("amphibian", ("amphibian.n.03",)),
    ("fish", ("fish.n.01",)),
    ("insect", ("insect.n.01",)),
    ("arachnid", ("arachnid.n.01",)),
    ("crustacean", ("crustacean.n.01",)),
    ("other animal", ("animal.n.01",)),
    ("fruit and vegetable", ("fruit.n.01", "vegetable.n.01")),
    ("plant and fungus", ("plant.n.02", "fungus.n.01")),
    ("food and drink", ("food.n.01", "food.n.02")),
    # conveyance.n.03 also covers public transport, which is not under vehicle.n.01
    ("vehicle", ("vehicle.n.01", "conveyance.n.03")),
    ("musical instrument", ("musical_instrument.n.01",)),
    ("clothing and footwear", ("clothing.n.01", "footwear.n.01", "footwear.n.02")),
    ("furniture", ("furniture.n.01",)),
    ("building and structure", ("structure.n.01",)),
    ("electronic equipment", ("electronic_equipment.n.01", "computer.n.01", "electronic_device.n.01")),
    ("household appliance", ("appliance.n.02", "kitchen_utensil.n.01")),
    ("sports and game equipment", ("sports_equipment.n.01", "game_equipment.n.01")),
    ("weapon", ("weapon.n.01",)),
    ("measuring instrument", ("measuring_instrument.n.01",)),
    ("container", ("container.n.01",)),
    ("tool and device", ("device.n.01", "implement.n.01", "equipment.n.01")),
    ("other artifact", ("artifact.n.01",)),
    ("natural scene", ("geological_formation.n.01",)),
    ("person", ("person.n.01",)),
]


def ancestors(synset) -> set:
    """All hypernyms of a synset, itself included."""
    seen = {synset}
    stack = [synset]
    while stack:
        current = stack.pop()
        for parent in current.hypernyms() + current.instance_hypernyms():
            if parent not in seen:
                seen.add(parent)
                stack.append(parent)
    return seen


def group_of(wnid: str, table) -> str:
    synset = wn.synset_from_pos_and_offset("n", int(wnid[1:]))
    above = ancestors(synset)
    for name, synsets in table:
        if any(s in above for s in synsets):
            return name
    return "other"


def read_classes(path: Path) -> list[str]:
    """One wnid per line, or the Keras ``imagenet_class_index.json``."""
    if path.suffix == ".json":
        index = json.loads(path.read_text(encoding="utf-8"))
        return [index[str(i)][0] for i in range(len(index))]
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classes", required=True, help="splits/classes.txt or imagenet_class_index.json")
    parser.add_argument("--out", default="ssl_imagenet/data/imagenet_groups.csv")
    args = parser.parse_args()

    table = [(name, tuple(wn.synset(s) for s in synsets)) for name, synsets in GROUPS]
    classes = read_classes(Path(args.classes))
    groups = [group_of(wnid, table) for wnid in classes]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["wnid", "group"])
        writer.writerows(zip(classes, groups))

    counts = Counter(groups)
    for name, _ in GROUPS + [("other", ())]:
        if counts.get(name):
            print(f"{counts[name]:5d}  {name}")
    print(f"{len(classes):5d}  classes -> {out}")


if __name__ == "__main__":
    main()
