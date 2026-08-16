"""Train compound-scaled EfficientNet models on an ImageFolder dataset."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch import amp
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

from efficientnet_pytorch import get_model


SCALING_CONFIGS = (
    (1.20, 1.10, 1.15),
    (1.00, 1.41, 1.00),
    (1.10, 1.35, 1.00),
    (1.00, 1.00, 1.41),
    (1.10, 1.00, 1.35),
    (1.60, 1.10, 1.05),
    (1.00, 1.20, 1.20),
    (1.30, 1.25, 1.00),
    (1.40, 1.00, 1.20),
    (1.15, 1.25, 1.15),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EfficientNet compound-scaling training and distillation"
    )
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--val-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--experiment", default="scaling_search")
    parser.add_argument(
        "--config-idx",
        type=int,
        action="append",
        help="Run one preset index (0-9); repeat to select several. Defaults to all.",
    )
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--gamma", type=float)

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--optimizer", choices=("sgd", "adamw", "rmsprop"), default="adamw"
    )
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")

    parser.add_argument("--kd", action="store_true")
    parser.add_argument("--teacher-checkpoint", type=Path)
    parser.add_argument("--lambda-kd", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=20.0)
    parser.add_argument("--stochastic-depth-survival", type=float, default=0.8)
    return parser.parse_args()


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    fail = parser.error if parser is not None else lambda message: (_ for _ in ()).throw(ValueError(message))
    custom = (args.alpha, args.beta, args.gamma)
    if any(value is not None for value in custom) and not all(
        value is not None for value in custom
    ):
        fail("--alpha, --beta and --gamma must be supplied together")
    if args.config_idx and all(value is not None for value in custom):
        fail("preset indices and custom scaling values cannot be combined")
    if args.config_idx and any(index not in range(len(SCALING_CONFIGS)) for index in args.config_idx):
        fail("--config-idx must be between 0 and 9")
    if args.kd and args.teacher_checkpoint is None:
        fail("--teacher-checkpoint is required with --kd")
    if not 0.0 <= args.lambda_kd <= 1.0:
        fail("--lambda-kd must be between 0 and 1")
    if args.epochs <= 0 or not 0 <= args.warmup_epochs < args.epochs:
        fail("require epochs > 0 and 0 <= warmup-epochs < epochs")
    if args.grad_accum <= 0 or args.eval_every <= 0:
        fail("--grad-accum and --eval-every must be positive")


def selected_configs(args: argparse.Namespace):
    if args.alpha is not None:
        return [("custom", (args.alpha, args.beta, args.gamma))]
    indices = args.config_idx if args.config_idx else range(len(SCALING_CONFIGS))
    return [(f"config_{index}", SCALING_CONFIGS[index]) for index in indices]


def build_loaders(args: argparse.Namespace, image_size: int, device: torch.device):
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    )
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.IMAGENET),
            transforms.ToTensor(),
            normalize,
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(round(image_size / 0.875)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    train_set = datasets.ImageFolder(args.data_path, transform=train_transform)
    val_set = datasets.ImageFolder(args.val_path, transform=val_transform)
    if train_set.class_to_idx != val_set.class_to_idx:
        raise ValueError("training and validation class mappings do not match")

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    val_loader = DataLoader(val_set, shuffle=False, **loader_options)
    return train_set, train_loader, val_loader


def build_teacher(
    checkpoint_path: Path, num_classes: int, device: torch.device
) -> nn.Module:
    teacher = models.resnet18(weights=None, num_classes=num_classes).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    else:
        state_dict = checkpoint
    teacher.load_state_dict(state_dict)
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


def build_optimizer(args: argparse.Namespace, model: nn.Module):
    if args.optimizer == "rmsprop":
        return optim.RMSprop(
            model.parameters(),
            lr=args.lr,
            alpha=0.9,
            momentum=0.9,
            weight_decay=1e-5,
        )
    if args.optimizer == "sgd":
        return optim.SGD(
            model.parameters(), lr=args.lr, momentum=0.9, weight_decay=4e-5
        )
    return optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)


def build_scheduler(args: argparse.Namespace, optimizer: optim.Optimizer):
    if args.warmup_epochs == 0:
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
    warmup = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=args.warmup_epochs,
    )
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs - args.warmup_epochs,
        eta_min=1e-6,
    )
    return optim.lr_scheduler.SequentialLR(
        optimizer, [warmup, cosine], milestones=[args.warmup_epochs]
    )


def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    if not path.is_file():
        return 0, 0.0
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    return checkpoint["epoch"], checkpoint.get("best_acc", 0.0)


def save_checkpoint(path, epoch, model, optimizer, scheduler, scaler, best_acc, scaling):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_acc": best_acc,
            "alpha": scaling[0],
            "beta": scaling[1],
            "gamma": scaling[2],
        },
        path,
    )


def train_one_epoch(model, teacher, loader, optimizer, scaler, device, args, criterion):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    use_amp = device.type == "cuda"
    progress = tqdm(loader, desc="train", leave=False)

    for batch_index, (images, labels) in enumerate(progress):
        started = time.perf_counter()
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        group_start = (batch_index // args.grad_accum) * args.grad_accum
        group_size = min(args.grad_accum, len(loader) - group_start)

        with amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            ce_loss = criterion(logits, labels)
            loss = ce_loss
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(images)
                kd_loss = F.kl_div(
                    F.log_softmax(logits / args.temperature, dim=1),
                    F.softmax(teacher_logits / args.temperature, dim=1),
                    reduction="batchmean",
                ) * args.temperature**2
                loss = (1.0 - args.lambda_kd) * ce_loss + args.lambda_kd * kd_loss

        scaler.scale(loss / group_size).backward()
        should_step = (batch_index + 1) % args.grad_accum == 0 or batch_index + 1 == len(loader)
        if should_step:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            seconds=f"{time.perf_counter() - started:.3f}",
        )
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="validate", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        predictions = model(images).argmax(dim=1)
        total += labels.size(0)
        correct += predictions.eq(labels).sum().item()
    return 100.0 * correct / total


def run_config(args, name, scaling, device):
    alpha, beta, gamma = scaling
    image_size = round(224 * gamma)
    train_set, train_loader, val_loader = build_loaders(args, image_size, device)
    model = get_model(
        alpha,
        beta,
        gamma,
        num_classes=len(train_set.classes),
        sd_prob=args.stochastic_depth_survival,
    ).to(device)
    teacher = (
        build_teacher(args.teacher_checkpoint, len(train_set.classes), device)
        if args.kd
        else None
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(args, model)
    scheduler = build_scheduler(args, optimizer)
    scaler = amp.GradScaler("cuda", enabled=device.type == "cuda")

    experiment_dir = args.output_dir / args.experiment / name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = experiment_dir / "latest_checkpoint.pth"
    start_epoch, best_acc = (0, 0.0)
    if not args.no_resume:
        start_epoch, best_acc = load_checkpoint(
            checkpoint_path, model, optimizer, scheduler, scaler, device
        )
    if start_epoch >= args.epochs:
        print(f"{name}: already completed {start_epoch} epochs")
        return

    with (experiment_dir / "results.txt").open("a", encoding="utf-8") as log_file:
        for epoch in range(start_epoch, args.epochs):
            average_loss = train_one_epoch(
                model,
                teacher,
                train_loader,
                optimizer,
                scaler,
                device,
                args,
                criterion,
            )
            scheduler.step()
            if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
                accuracy = evaluate(model, val_loader, device)
                best_acc = max(best_acc, accuracy)
                message = (
                    f"Epoch {epoch + 1}: loss={average_loss:.4f}, "
                    f"val_acc={accuracy:.2f}%, best={best_acc:.2f}%"
                )
                print(f"{name}: {message}")
                log_file.write(message + "\n")
                log_file.flush()
                save_checkpoint(
                    checkpoint_path,
                    epoch + 1,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    best_acc,
                    scaling,
                )


def main():
    args = parse_args()
    validate_args(args)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name, scaling in selected_configs(args):
        run_config(args, name, scaling, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
