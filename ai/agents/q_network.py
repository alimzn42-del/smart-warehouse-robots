"""Q-network of the DQN agent (task B16): a fully convolutional CNN (D5).

State image (channels, height, width) -> Q-map (n_q_channels, height, width).
Each cell of the Q-map holds the Q-value of one decision (robot + shelf floor at that cell).
"""
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, in_channels, n_q_channels, hidden=32, dilations=(1, 2, 4, 8)):
        super().__init__()
        layers = []
        channels = in_channels
        for d in dilations:
            # 3x3 filter, neighbours d cells apart; padding = d keeps the map size.
            layers.append(nn.Conv2d(channels, hidden, kernel_size=3, dilation=d, padding=d))
            layers.append(nn.ReLU())
            channels = hidden
        # 1x1 filter: turns the hidden maps of each cell into its Q-values.
        layers.append(nn.Conv2d(channels, n_q_channels, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        """obs: (batch, in_channels, height, width) -> (batch, n_q_channels, height, width)."""
        return self.net(obs)


def action_q_values(q_map, action_cells):
    """(batch, n_q_channels, H, W) -> (batch, n_actions): the Q-value of each action."""
    c, y, x = action_cells[:, 0], action_cells[:, 1], action_cells[:, 2]
    return q_map[:, c, y, x]


def masked(q_values, mask):
    """Forbidden actions (mask 0) get -inf, so max and argmax never pick them."""
    return q_values.masked_fill(mask == 0, float("-inf"))


def decode_action(action, env):
    """Action number -> (robot, slot, floor). slot and floor are None for the pickup action."""
    robot, k = divmod(int(action), env.per_robot)
    if k == env.pickup_k:
        return robot, None, None
    return robot, k // env.levels, k % env.levels
