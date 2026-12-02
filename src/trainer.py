
"""Training and evaluation utilities for recurrent classifiers."""

import random
import time

import numpy as np
import torch
from torch import nn

from src.metrics import compute_metrics


def set_seed(seed):
    """Initialize experiment random number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_epoch(model, loader, optimizer, criterion, device):
    """Execute one training epoch."""

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(X)
        loss = criterion(logits, y)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()

        batch_size = y.size(0)

        total_loss += loss.item() * batch_size

        total_correct += (
            logits.argmax(dim=1) == y
        ).sum().item()

        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    """Evaluate a model without parameter updates."""

    model.eval()

    total_loss = 0.0
    total_samples = 0

    labels = []
    probabilities = []

    for X, y in loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(X)
        loss = criterion(logits, y)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite evaluation loss.")

        probs = torch.softmax(logits, dim=1)

        total_loss += loss.item() * y.size(0)
        total_samples += y.size(0)

        labels.append(y.cpu().numpy())
        probabilities.append(probs.cpu().numpy())

    y_true = np.concatenate(labels)
    y_prob = np.concatenate(probabilities)

    metrics = compute_metrics(y_true, y_prob)
    metrics["loss"] = total_loss / total_samples

    return metrics, y_true, y_prob


def fit(
    model,
    train_loader,
    val_loader,
    config,
    device,
    checkpoint_path,
):
    """Train a model and retain its best validation checkpoint."""

    training = config["training"]

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training["learning_rate"],
    )

    criterion = nn.CrossEntropyLoss()

    history = []
    best_score = -float("inf")
    best_epoch = 0

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    for epoch in range(1, training["epochs"] + 1):

        torch.cuda.synchronize()
        epoch_start = time.perf_counter()

        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        val_metrics, _, _ = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        torch.cuda.synchronize()

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "validation_loss": val_metrics["loss"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
            "validation_balanced_accuracy": (
                val_metrics["balanced_accuracy"]
            ),
            "epoch_time_seconds": epoch_time,
        }

        history.append(record)

        improved = val_metrics["macro_f1"] > best_score

        if improved:
            best_score = val_metrics["macro_f1"]
            best_epoch = epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "validation_macro_f1": best_score,
                },
                checkpoint_path,
            )

        print(
            f"EPOCH {epoch:03d}/{training['epochs']:03d} | "
            f"TRAIN LOSS={train_metrics['loss']:.5f} | "
            f"TRAIN ACC={train_metrics['accuracy']:.4f} | "
            f"VAL LOSS={val_metrics['loss']:.5f} | "
            f"VAL ACC={val_metrics['accuracy']:.4f} | "
            f"VAL F1={val_metrics['macro_f1']:.4f} | "
            f"TIME={epoch_time:.2f}s"
            f"{' | BEST' if improved else ''}",
            flush=True,
        )

    torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_score,
        "training_time_seconds": training_time,
    }
