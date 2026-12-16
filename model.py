"""SIREN coordinate network for pairwise image registration."""

from collections import OrderedDict
from math import sqrt

import torch
from torch import nn


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        bound = 1 / self.in_features if self.is_first else sqrt(6 / self.in_features) / self.omega_0
        self.linear.weight.uniform_(-bound, bound)

    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

    def forward_with_intermediate(self, input):
        intermediate = self.omega_0 * self.linear(input)
        return torch.sin(intermediate), intermediate


class Siren(nn.Module):
    """An input sine layer, hidden sine layers and an output projection."""

    def __init__(
        self,
        in_features,
        hidden_features,
        hidden_layers,
        out_features,
        outermost_linear=False,
        first_omega_0=30,
        hidden_omega_0=30.0,
    ):
        super().__init__()
        layers = [SineLayer(in_features, hidden_features, is_first=True, omega_0=first_omega_0)]
        for _ in range(hidden_layers):
            layers.append(SineLayer(hidden_features, hidden_features, omega_0=hidden_omega_0))

        if outermost_linear:
            output = nn.Linear(hidden_features, out_features)
            bound = sqrt(6 / hidden_features) / hidden_omega_0
            with torch.no_grad():
                output.weight.uniform_(-bound, bound)
        else:
            output = SineLayer(hidden_features, out_features, omega_0=hidden_omega_0)
        self.net = nn.Sequential(*layers, output)

    def forward(self, coords):
        """Return both predictions and the coordinates used for spatial derivatives."""
        coords = coords.clone().detach().requires_grad_(True)
        return self.net(coords), coords

    def forward_with_activations(self, coords, retain_grad=False):
        """Collect pre- and post-activation values for visualization."""
        x = coords.clone().detach().requires_grad_(True)
        activations = OrderedDict(input=x)
        for layer in self.net:
            if isinstance(layer, SineLayer):
                x, intermediate = layer.forward_with_intermediate(x)
                values = (intermediate, x)
            else:
                x = layer(x)
                values = (x,)
            for value in values:
                if retain_grad:
                    value.retain_grad()
                activations[f"{layer.__class__}_{len(activations) - 1}"] = value
        return activations
