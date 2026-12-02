
"""Execute an individual controlled classification experiment."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import DryBeanWindowDataset
from src.models.factory import build_model, count_parameters
from src.trainer import set_seed, fit, evaluate


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--architecture",
        choices=["RNN", "LSTM"],
        required=True,
    )

    parser.add_argument(
        "--window",
        type=int,
        choices=[20, 30, 90],
        required=True,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        choices=[0.05, 0.20, 0.50],
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    return parser.parse_args()


def load_partition(name):
    directory = ROOT / "data/processed"

    with np.load(
        directory / f"{name}.npz",
        allow_pickle=False,
    ) as data:
        partition = {
            key: data[key] for key in data.files
        }

    partition["neighbors"] = np.load(
        directory / "windows" / f"{name}_neighbors.npy",
        allow_pickle=False,
    )

    return partition


def create_loader(
    partition,
    X_train,
    window_size,
    batch_size,
    shuffle,
    seed,
):
    dataset = DryBeanWindowDataset(
        X=partition["X"],
        y=partition["y"],
        X_train=X_train,
        neighbor_indices=partition["neighbors"],
        window_size=window_size,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
        generator=generator,
    )


def main():
    args = parse_arguments()

    with (ROOT / "configs/experiment.yaml").open(
        "r", encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    if args.pilot:
        config["training"]["epochs"] = 5

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    set_seed(args.seed)

    device = torch.device("cuda")

    run_id = (
        f"{args.architecture.lower()}"
        f"_w{args.window}"
        f"_d{int(round(args.dropout * 100)):02d}"
        f"_s{args.seed}"
    )

    if args.pilot:
        run_id = f"pilot_{run_id}"

    results_root = ROOT / "results"

    if args.pilot:
        results_root = results_root / "pilot"

    metrics_dir = results_root / "metrics"
    history_dir = results_root / "training_history"
    predictions_dir = results_root / "predictions"

    checkpoint_dir = ROOT / "models/checkpoints"

    if args.pilot:
        checkpoint_dir = checkpoint_dir / "pilot"

    for directory in (
        metrics_dir,
        history_dir,
        predictions_dir,
        checkpoint_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    metrics_path = metrics_dir / f"{run_id}.json"

    if metrics_path.exists():
        raise FileExistsError(
            f"Completed experiment already exists: {run_id}"
        )

    train = load_partition("train")
    validation = load_partition("validation")

    batch_size = config["training"]["batch_size"]

    train_loader = create_loader(
        train,
        train["X"],
        args.window,
        batch_size,
        True,
        args.seed,
    )

    val_loader = create_loader(
        validation,
        train["X"],
        args.window,
        batch_size,
        False,
        args.seed,
    )

    model = build_model(
        args.architecture,
        config,
        args.dropout,
    ).to(device)

    parameter_count = count_parameters(model)

    print("=" * 75)
    print("CLASSIFICATION EXPERIMENT")
    print("=" * 75)
    print("Run ID:", run_id)
    print("Architecture:", args.architecture)
    print("Window size:", args.window)
    print("Dropout:", args.dropout)
    print("Seed:", args.seed)
    print("Epochs:", config["training"]["epochs"])
    print("Parameters:", parameter_count)
    print("GPU:", torch.cuda.get_device_name(0))
    print("=" * 75)

    torch.cuda.reset_peak_memory_stats()

    training_result = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        checkpoint_path=checkpoint_dir / f"{run_id}.pt",
    )

    history = training_result.pop("history")

    pd.DataFrame(history).to_csv(
        history_dir / f"{run_id}.csv",
        index=False,
    )

    criterion = nn.CrossEntropyLoss()

    validation_metrics, _, _ = evaluate(
        model,
        val_loader,
        criterion,
        device,
    )

    result = {
        "run_id": run_id,
        "pilot": args.pilot,
        "architecture": args.architecture,
        "window_size": args.window,
        "dropout": args.dropout,
        "seed": args.seed,
        "epochs": config["training"]["epochs"],
        "batch_size": batch_size,
        "learning_rate": config["training"]["learning_rate"],
        "hidden_size": config["model"]["hidden_size"],
        "num_layers": config["model"]["num_layers"],
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "gradient_clip_norm": 1.0,
        "parameter_count": parameter_count,
        "device": torch.cuda.get_device_name(0),
        "pytorch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "peak_gpu_memory_mb": (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        ),
        **training_result,
        "validation_metrics": validation_metrics,
    }

    if not args.pilot:
        test = load_partition("test")

        test_loader = create_loader(
            test,
            train["X"],
            args.window,
            batch_size,
            False,
            args.seed,
        )

        test_metrics, y_true, probabilities = evaluate(
            model,
            test_loader,
            criterion,
            device,
        )

        result["test_metrics"] = test_metrics

        predictions = pd.DataFrame({
            "sample_index": test["indices"],
            "y_true": y_true,
            "y_pred": probabilities.argmax(axis=1),
        })

        for i in range(probabilities.shape[1]):
            predictions[f"probability_{i}"] = (
                probabilities[:, i]
            )

        predictions.to_csv(
            predictions_dir / f"{run_id}.csv",
            index=False,
        )

    temporary_path = metrics_path.with_suffix(".tmp")

    with temporary_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=4)

    temporary_path.replace(metrics_path)

    print("=" * 75)
    print(json.dumps(result, indent=4))
    print("=" * 75)
    print("EXPERIMENT: COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
