"""DQN agent (task B16): online and target Q-networks, ε-greedy action choice."""
import copy

import numpy as np
import torch
from torch import nn

from ai.agents.q_network import QNetwork, action_q_values, masked


def linear_epsilon(episode, start, end, decay_episodes):
    """ε of this episode: straight line from start to end, then stays at end (rl_equations.md, 3)."""
    if episode >= decay_episodes:
        return end
    return start + (episode / decay_episodes) * (end - start)


class DQNAgent:
    def __init__(self, env, hidden=32, dilations=(1, 2, 4, 8), gamma=0.99, lr=1e-4, device="cpu"):
        self.device = torch.device(device)
        self.online = QNetwork(env.observation_space.shape[0], env.n_q_channels,
                               hidden, dilations).to(self.device)
        self.target = copy.deepcopy(self.online)
        self.target.requires_grad_(False)
        self.action_cells = torch.as_tensor(env.action_cells, device=self.device)
        self.gamma = gamma
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)

    def sync_target(self):
        """Hard update: copy the online weights into the target network."""
        self.target.load_state_dict(self.online.state_dict())

    def act(self, obs, mask, epsilon, rng):
        """ε-greedy over the allowed actions only."""
        allowed = np.flatnonzero(mask)
        if rng.random() < epsilon:
            return int(rng.choice(allowed))
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, device=self.device).unsqueeze(0)
            mask_t = torch.as_tensor(mask, device=self.device).unsqueeze(0)
            q = action_q_values(self.online(obs_t), self.action_cells)
            return int(masked(q, mask_t).argmax())

    def learn(self, batch):
        """One gradient step on a batch from the replay buffer. Returns the loss value."""
        obs, actions, rewards, next_obs, next_masks, dones = (
            torch.as_tensor(x, device=self.device) for x in batch)

        # Prediction: Q of the action that was taken.
        q_all = action_q_values(self.online(obs), self.action_cells)
        q = q_all[torch.arange(len(actions), device=self.device), actions]

        # Target: reward + γ × best allowed Q of the next state (target network, no training).
        with torch.no_grad():
            next_masks[next_masks.sum(dim=1) == 0] = 1   # no next decision: open all actions
            next_q = action_q_values(self.target(next_obs), self.action_cells)
            next_best = masked(next_q, next_masks).max(dim=1).values
            y = rewards + self.gamma * (1 - dones) * next_best

        loss = nn.functional.smooth_l1_loss(q, y)   # Huber loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
