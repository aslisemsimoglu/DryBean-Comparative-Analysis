
"""Validate recurrent architectures and dropout configurations on CUDA."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import DryBeanWindowDataset
from src.models.factory import build_model, count_parameters


def validate_dropout(model, device, probability):
    """Verify stochastic masking and evaluation behavior."""

    dropout = model.dropout

    if dropout.p != probability:
        raise ValueError("Dropout probability mismatch.")

    x = torch.ones(
        (1024, 128),
        device=device,
    )

    dropout.train()

    with torch.no_grad():
        output = dropout(x)

    observed_rate = (
        (output == 0).float().mean().item()
    )

    if abs(observed_rate - probability) > 0.02:
        raise ValueError("Unexpected dropout masking rate.")

    dropout.eval()

    with torch.no_grad():
        output = dropout(x)

    if not torch.equal(x, output):
        raise ValueError("Evaluation dropout is active.")

    return observed_rate


def main():
    with (ROOT / "configs/experiment.yaml").open(
        "r", encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda")

    processed = ROOT / "data/processed"

    with np.load(
        processed / "train.npz",
        allow_pickle=False,
    ) as data:
        X = data["X"]
        y = data["y"]

    neighbors = np.load(
        processed / "windows/train_neighbors.npy",
        allow_pickle=False,
    )

    architectures = config["model"]["architectures"]
    window_sizes = config["window"]["sizes"]
    dropout_rates = config["model"]["dropout_rates"]

    criterion = nn.CrossEntropyLoss()

    records = []

    print("=" * 75)
    print("MODEL ARCHITECTURE VALIDATION")
    print("=" * 75)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    print("=" * 75)

    combinations = itertools.product(
        architectures,
        window_sizes,
        dropout_rates,
    )

    for architecture, window_size, dropout in combinations:

        dataset = DryBeanWindowDataset(
            X=X,
            y=y,
            X_train=X,
            neighbor_indices=neighbors,
            window_size=window_size,
        )

        loader = DataLoader(
            dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=0,
        )

        batch_X, batch_y = next(iter(loader))

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        model = build_model(
            architecture,
            config,
            dropout,
        ).to(device)

        observed_dropout = validate_dropout(
            model,
            device,
            dropout,
        )

        model.train()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["training"]["learning_rate"],
        )

        initial_weight = (
            model.classifier.weight.detach().clone()
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(batch_X)

        expected_shape = (
            len(batch_y),
            config["data"]["num_classes"],
        )

        if logits.shape != expected_shape:
            raise ValueError("Output shape mismatch.")

        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite model output.")

        loss = criterion(logits, batch_y)

        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss.")

        loss.backward()

        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                raise ValueError(
                    f"Missing gradient: {name}"
                )

            if not torch.isfinite(parameter.grad).all():
                raise ValueError(
                    f"Non-finite gradient: {name}"
                )

        optimizer.step()

        if torch.equal(
            initial_weight,
            model.classifier.weight.detach(),
        ):
            raise ValueError("Optimizer update failed.")

        model.eval()

        with torch.no_grad():
            prediction_a = model(batch_X)
            prediction_b = model(batch_X)

        if not torch.allclose(
            prediction_a,
            prediction_b,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError(
                "Evaluation output is not deterministic."
            )

        parameter_count = count_parameters(model)

        record = {
            "architecture": architecture,
            "window_size": int(window_size),
            "dropout": float(dropout),
            "observed_dropout": float(observed_dropout),
            "parameters": parameter_count,
            "input_shape": list(batch_X.shape),
            "output_shape": list(logits.shape),
            "initial_batch_loss": float(loss.item()),
            "device": str(device),
            "forward_pass": "PASS",
            "backward_pass": "PASS",
            "optimizer_step": "PASS",
            "dropout_validation": "PASS",
            "evaluation_validation": "PASS",
        }

        records.append(record)

        print(
            f"{architecture:4} | "
            f"W={window_size:2} | "
            f"D={dropout:.2f} | "
            f"MASK={observed_dropout:.4f} | "
            f"PARAMS={parameter_count:6,} | "
            f"LOSS={loss.item():.6f} | PASS"
        )

        del model, optimizer, logits, loss

    output_dir = ROOT / "results/model_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "model_audit.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(records, file, indent=4)

    print("=" * 75)
    print(f"VALIDATED CONFIGURATIONS: {len(records)}")
    print("MODEL VALIDATION: PASS")
    print("=" * 75)


if __name__ == "__main__":
    main()
