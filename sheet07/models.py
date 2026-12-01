"""Pretrained networks for Exercise Sheet 07, Exercise 3."""

import torch
from torch import nn
from torchvision.models import resnet18

RELEASE_URL = "https://github.com/sciai-lab/mlph-26w/releases/download/sheet07-networks"


class CentrePool(nn.Module):
    def forward(self, features):
        # A 128 x 128 input gives a 4 x 4 feature map.
        return features[..., 1:3, 1:3].mean(dim=(-2, -1), keepdim=True)


class SheetNetwork(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = resnet18(weights=None, num_classes=num_classes)
        self.net.avgpool = CentrePool()
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
        self.register_buffer("std", torch.ones(1, 3, 1, 1))

    def forward(self, image):
        return self.net((image - self.mean) / self.std)

    def pre_relu(self, image, stage):
        """Return the residual sum immediately before the stage's final ReLU."""
        block = getattr(self.net, stage)[-1]
        activations = []

        def save_input(module, inputs):
            # The block reuses its in-place ReLU. Preserve the last call's input.
            activations.append(inputs[0].clone())

        hook = block.relu.register_forward_pre_hook(save_input)
        try:
            self(image)
        finally:
            hook.remove()
        return activations[-1]


def load_network(name, device="cpu"):
    """Load A, B or A0 with fixed weights and differentiable inputs.

    The weights are downloaded once from the course repository's release and
    cached by PyTorch (by default in ~/.cache/torch/hub/checkpoints).
    """
    classes = {"A": 10, "B": 6, "A0": 10}
    model = SheetNetwork(classes[name])
    state = torch.hub.load_state_dict_from_url(
        f"{RELEASE_URL}/{name}.pt",
        map_location="cpu",
        file_name=f"mlph26w-sheet07-{name}.pt",
        weights_only=True,
    )
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False)
