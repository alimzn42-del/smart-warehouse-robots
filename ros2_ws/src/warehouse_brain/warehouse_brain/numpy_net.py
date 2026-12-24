"""B20: the trained Q-network, computed with numpy only (ROS has no torch)."""

# Same calculation as ai/agents/q_network.py. The file is made by ai/scripts/export_policy.py.

import numpy as np


class NumpyNet:
    """Read the exported weights and compute the Q-values."""

    def __init__(self, path):
        """Load every array of the .npz file."""
        with np.load(path) as file:
            self.data = {name: file[name] for name in file.files}
        self.n_layers = len(self.data['dilations'])

    def q_values(self, obs):
        """Return one Q-value per action for an observation (channels, height, width)."""
        x = obs
        for i, dilation in enumerate(self.data['dilations']):
            x = self._conv3x3(x, self.data[f'weight_{i}'], self.data[f'bias_{i}'], int(dilation))
            x = np.maximum(x, 0.0)                                      # ReLU
        last = self.n_layers                                            # the 1x1 layer
        q_map = np.tensordot(self.data[f'weight_{last}'][:, :, 0, 0], x, axes=1)
        q_map += self.data[f'bias_{last}'][:, None, None]
        channel, y, x_cell = self.data['action_cells'].T
        return q_map[channel, y, x_cell]

    @staticmethod
    def _conv3x3(x, weight, bias, d):
        """Apply a 3x3 filter whose cells are d apart; zeros around the map keep its size."""
        _, height, width = x.shape
        padded = np.pad(x, ((0, 0), (d, d), (d, d)))
        out = np.zeros((len(weight), height, width), dtype=x.dtype)
        for row in range(3):
            for col in range(3):
                # The whole map, seen from one of the 9 filter cells
                part = padded[:, row * d:row * d + height, col * d:col * d + width]
                out += np.tensordot(weight[:, :, row, col], part, axes=1)
        return out + bias[:, None, None]
