
"""Model construction and trainable parameter utilities."""

from src.models.rnn import RNNClassifier
from src.models.lstm import LSTMClassifier


MODEL_REGISTRY = {
    "RNN": RNNClassifier,
    "LSTM": LSTMClassifier,
}


def build_model(architecture, config, dropout):
    """Instantiate a model using the experiment configuration."""

    architecture = architecture.upper()

    if architecture not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    if not 0 <= dropout < 1:
        raise ValueError("Invalid dropout probability.")

    return MODEL_REGISTRY[architecture](
        input_size=config["data"]["input_features"],
        hidden_size=config["model"]["hidden_size"],
        num_layers=config["model"]["num_layers"],
        num_classes=config["data"]["num_classes"],
        dropout=dropout,
    )


def count_parameters(model):
    """Return the number of trainable parameters."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
