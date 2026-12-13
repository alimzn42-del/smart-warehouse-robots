"""Q-networks of the learning track (L1): the CNN (QNetwork) or an attention network.

Both map the same state image (channels, H, W) to the same Q-map (n_q_channels, H, W),
so the action cells, the agent and the training script do not change.

AttentionQNetwork: every cell of the grid is a token (its channel values -> d_model numbers,
plus a learned position vector, since attention alone does not know where a cell is).
Transformer encoder layers let every cell look at every other cell in one step; a linear
head gives the n_q_channels values of each cell.
Fused attention kernels are switched off: their backward pass is not deterministic on the GPU.
"""
import torch
from torch import nn

from ai.agents.q_network import QNetwork

if torch.cuda.is_available():
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)


class AttentionQNetwork(nn.Module):
    def __init__(self, in_channels, n_q_channels, height, width, d_model=64, layers=3, heads=4):
        super().__init__()
        self.embed = nn.Linear(in_channels, d_model)
        self.pos = nn.Parameter(torch.randn(1, height * width, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_q_channels)

    def forward(self, obs):
        b, _, h, w = obs.shape
        x = obs.flatten(2).transpose(1, 2)                  # (batch, cells, channels)
        x = self.encoder(self.embed(x) + self.pos)
        q = self.head(self.norm(x))                         # (batch, cells, n_q_channels)
        return q.transpose(1, 2).reshape(b, -1, h, w)


def build_q_network(env, network):
    """network: the `network:` section of a config. type: cnn (default) or attention."""
    channels, height, width = env.observation_space.shape
    if network.get("type", "cnn") == "attention":
        return AttentionQNetwork(channels, env.n_q_channels, height, width,
                                 network.get("d_model", 64), network.get("layers", 3),
                                 network.get("heads", 4))
    return QNetwork(channels, env.n_q_channels, network.get("hidden", 32),
                    network.get("dilations", (1, 2, 4, 8)))