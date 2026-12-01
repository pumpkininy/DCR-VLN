import inspect
from collections.abc import Mapping


def load_navigator_weights(path):
    """Read a tensor state dict or an inference export that wraps the state dict."""
    import torch

    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    checkpoint = torch.load(path, **kwargs)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected V1-FB navigator inference weights")
    if "state_dict" in checkpoint:
        seed = checkpoint.get("seed", 0)
        weights = checkpoint["state_dict"]
    else:
        seed = 0
        weights = checkpoint
    if (
        not isinstance(seed, int)
        or not isinstance(weights, Mapping)
        or not weights
        or not all(isinstance(name, str) and torch.is_tensor(value) for name, value in weights.items())
    ):
        raise ValueError("Expected a navigator tensor state_dict with an optional integer seed")
    return weights, seed
