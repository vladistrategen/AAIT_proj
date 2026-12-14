"""Shared data and evaluation code for the semi-supervised ImageNet project.

This package is the first project artifact: the labelled / unlabelled / dev
splits, the data pipeline with weak and strong augmentation, and the eval
script that every run is scored with.

:mod:`ssl_imagenet.splits`, :mod:`ssl_imagenet.stats` and
:mod:`ssl_imagenet.aggregate_seeds` need only the standard library; everything
else needs ``torch`` and ``torchvision``.
"""

__version__ = "0.1.0"
