# EfficientNet compound-scaling training

This repository contains the reusable training code from the EfficientNet scaling experiments. It supports the ten original compound-scaling presets, custom scaling factors, mixed-precision training, gradient accumulation, checkpoint resume, and optional ResNet-18 knowledge distillation.

No datasets, checkpoints, logs, experiment results, or machine-specific paths are included.

## Installation

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Dataset layout

Both the training and validation directories use the `torchvision.datasets.ImageFolder` layout:

```text
train/
  class_a/
  class_b/
val/
  class_a/
  class_b/
```

## Training

Run all ten scaling presets:

```bash
python train.py --data-path <train-dir> --val-path <val-dir>
```

Run one preset or a custom compound-scaling configuration:

```bash
python train.py --data-path <train-dir> --val-path <val-dir> --config-idx 5
python train.py --data-path <train-dir> --val-path <val-dir> --alpha 1.2 --beta 1.1 --gamma 1.15
```

Enable knowledge distillation with a ResNet-18 checkpoint trained for the same classes:

```bash
python train.py --data-path <train-dir> --val-path <val-dir> --kd --teacher-checkpoint <checkpoint>
```

Outputs default to `runs/` and are ignored by Git. Use `python train.py --help` for all options.

## Attribution

The vendored `efficientnet_pytorch` package is based on [EfficientNet-PyTorch 0.7.1](https://github.com/lukemelas/EfficientNet-PyTorch) and includes the local compound-scaling model factory. Its upstream Apache 2.0 license is retained in `LICENSE`.
