"""PPO agent (learning track L1): actor and critic, each its own network.

Actor:  the CNN (dilated 3x3 convs -> 1x1 conv) or, with network type attention, the attention
        network of ai/agents/networks.py -> n_q_channels maps; the cell of each action holds its logit.
Critic: its own dilated 3x3 convs -> mean over all cells -> linear -> V(s), one number.
The two nets do not share layers: with shared layers the critic's large errors (whole-day
returns, tens on crushing days) took the shared layers and the actor's imitation stalled
(64% after 10,000 steps vs 93.5% for the DQfD reference). Gradients are clipped per net.
Forbidden actions get a very low logit (not -inf, so entropy has no 0 * inf).
"""
import numpy as np
import torch
from torch import nn

from ai.agents.networks import AttentionQNetwork

NEG = -1e9


def conv_trunk(in_channels, hidden, dilations):
    layers, channels = [], in_channels
    for d in dilations:
        layers += [nn.Conv2d(channels, hidden, kernel_size=3, dilation=d, padding=d), nn.ReLU()]
        channels = hidden
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, in_channels, n_q_channels, hidden=32, dilations=(1, 2, 4, 8), network=None,
                 height=None, width=None):
        super().__init__()
        network = network or {}
        if network.get("type", "cnn") == "attention":
            self.actor = AttentionQNetwork(in_channels, n_q_channels, height, width,
                                           network.get("d_model", 64), network.get("layers", 3),
                                           network.get("heads", 4))
        else:
            self.actor = nn.Sequential(conv_trunk(in_channels, hidden, dilations),
                                       nn.Conv2d(hidden, n_q_channels, kernel_size=1))
        self.critic_trunk = conv_trunk(in_channels, hidden, dilations)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, obs):
        value = self.value_head(self.critic_trunk(obs).mean(dim=(2, 3))).squeeze(-1)
        return self.actor(obs), value


class PPOAgent:
    def __init__(self, env, hidden=32, dilations=(1, 2, 4, 8), lr=1e-4, device="cpu", network=None):
        self.device = torch.device(device)
        channels, height, width = env.observation_space.shape
        self.net = ActorCritic(channels, env.n_q_channels, hidden, dilations, network,
                               height, width).to(self.device)
        self.action_cells = torch.as_tensor(env.action_cells, device=self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.actor_params = list(self.net.actor.parameters())
        self.critic_params = list(self.net.critic_trunk.parameters()) + list(self.net.value_head.parameters())

    def tensors(self, *arrays):
        return [torch.as_tensor(np.asarray(a), device=self.device) for a in arrays]

    def heads(self, obs, masks):
        """(batch obs, batch masks) -> masked logits (batch, n_actions), V (batch)."""
        logit_map, value = self.net(obs)
        c, y, x = self.action_cells[:, 0], self.action_cells[:, 1], self.action_cells[:, 2]
        logits = logit_map[:, c, y, x].masked_fill(masks == 0, NEG)
        return logits, value

    def act(self, obs, mask, rng, greedy=False):
        """Greedy: the allowed action with the highest probability. Else: a draw."""
        with torch.no_grad():
            obs_t, mask_t = self.tensors(obs[None], mask[None])
            logits, _ = self.heads(obs_t, mask_t)
            if greedy:
                return int(logits.argmax())
            p = torch.softmax(logits, dim=1)[0].double().cpu().numpy()
        return int(rng.choice(len(p), p=p / p.sum()))

    def evaluate(self, obs, masks, actions):
        """log π(a|s), entropy of π(.|s), V(s) for a batch."""
        logits, value = self.heads(obs, masks)
        logp_all = torch.log_softmax(logits, dim=1)
        p_all = logp_all.exp()
        logp = logp_all.gather(1, actions[:, None]).squeeze(1)
        entropy = -(p_all * logp_all).sum(dim=1)
        return logp, entropy, value

    def step(self, loss, max_grad_norm=0.5):
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor_params, max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic_params, max_grad_norm)
        self.optimizer.step()
        return loss.item()