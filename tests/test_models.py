"""Unit tests for recurrent classification architectures."""

import itertools

import pytest
import torch
from torch import nn

from src.models.factory import build_model, count_parameters


CONFIG = {
    "data": {
        "input_features": 16,
        "num_classes": 7,
    },
    "model": {
        "hidden_size": 128,
        "num_layers": 1,
    },
}

ARCHITECTURES = ["RNN", "LSTM"]
WINDOW_SIZES = [20, 30, 90]
DROPOUT_RATES = [0.05, 0.20, 0.50]

EXPECTED_PARAMETERS = {
    "RNN": 19591,
    "LSTM": 75655,
}

CONFIGURATIONS = list(
    itertools.product(
        ARCHITECTURES,
        WINDOW_SIZES,
        DROPOUT_RATES,
    )
)


@pytest.mark.parametrize(
    "architecture,window_size,dropout",
    CONFIGURATIONS,
)
def test_forward_pass(architecture, window_size, dropout):
    model = build_model(architecture, CONFIG, dropout)
    model.eval()

    inputs = torch.randn(4, window_size, 16)

    with torch.no_grad():
        outputs = model(inputs)

    assert outputs.shape == (4, 7)
    assert torch.isfinite(outputs).all()


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_parameter_count(architecture):
    model = build_model(architecture, CONFIG, 0.20)

    assert count_parameters(model) == EXPECTED_PARAMETERS[
        architecture
    ]


@pytest.mark.parametrize(
    "architecture,dropout",
    list(itertools.product(ARCHITECTURES, DROPOUT_RATES)),
)
def test_dropout_behavior(architecture, dropout):
    torch.manual_seed(42)

    model = build_model(architecture, CONFIG, dropout)
    inputs = torch.ones(1024, 128)

    assert isinstance(model.dropout, nn.Dropout)
    assert model.dropout.p == pytest.approx(dropout)

    model.train()

    with torch.no_grad():
        outputs = model.dropout(inputs)

    observed_rate = (outputs == 0).float().mean().item()

    assert observed_rate == pytest.approx(
        dropout, abs=0.02
    )

    model.eval()

    with torch.no_grad():
        outputs = model.dropout(inputs)

    assert torch.equal(inputs, outputs)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_backward_pass(architecture):
    model = build_model(architecture, CONFIG, 0.20)
    model.train()

    inputs = torch.randn(8, 20, 16)
    targets = torch.arange(8) % 7

    criterion = nn.CrossEntropyLoss()

    loss = criterion(model(inputs), targets)

    assert torch.isfinite(loss)

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_optimizer_updates_parameters(architecture):
    model = build_model(architecture, CONFIG, 0.20)
    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    inputs = torch.randn(8, 20, 16)
    targets = torch.arange(8) % 7

    initial_weights = (
        model.classifier.weight.detach().clone()
    )

    optimizer.zero_grad()

    loss = nn.CrossEntropyLoss()(
        model(inputs), targets
    )

    loss.backward()
    optimizer.step()

    assert not torch.equal(
        initial_weights,
        model.classifier.weight.detach(),
    )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_evaluation_repeatability(architecture):
    model = build_model(architecture, CONFIG, 0.50)
    model.eval()

    inputs = torch.randn(4, 20, 16)

    with torch.no_grad():
        first = model(inputs)
        second = model(inputs)

    torch.testing.assert_close(first, second)


def test_unsupported_architecture():
    with pytest.raises(ValueError):
        build_model("UNKNOWN", CONFIG, 0.20)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, 1.5])
def test_invalid_dropout(dropout):
    with pytest.raises(ValueError):
        build_model("RNN", CONFIG, dropout)