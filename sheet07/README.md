# Exercise 3 · Loading the networks

Use Python with PyTorch and torchvision. Start Python or a notebook in the
`sheet07` directory, next to `models.py`. On first use, `load_network`
downloads the weights (about 45 MB per network) from the
[release](https://github.com/sciai-lab/mlph-26w/releases/tag/sheet07-networks)
of this repository and caches them, by default in
`~/.cache/torch/hub/checkpoints`.
This example selects one central unit and computes its input gradient.

```python
import torch
from models import load_network

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_network("A", device)  # also accepts "B" and "A0" (bonus)

noise = 0.02 * torch.randn(1, 3, 128, 128, device=device)
start = (model.mean + noise).clamp(0, 1)
image = start.clone().requires_grad_()

features = model.pre_relu(image, "layer1")  # also "layer3" or "layer4"
height, width = features.shape[-2:]
unit = features[0, 0, height // 2, width // 2]
gradient, = torch.autograd.grad(unit, image)
```

`model.mean` is the mean colour of the network's training images, the
"network's mean colour" of the sheet.

Use `model(image)` for the class scores before softmax. It normalizes RGB
inputs internally and averages the central two rows and columns of the final
feature map. Input values run from 0 to 1. The loader sets the network to
evaluation mode so that batch normalization uses its stored statistics.
Keep autograd enabled for the forward pass and recompute the objective at
the current image on each optimization step.

The networks also accept batches. Optimizing several images at once, for
example the eight channels of one layer as a batch of eight, keeps the run
time manageable on a CPU.
