"""DQN agent (task B16): online and target Q-networks, ε-greedy, Double DQN, DQfD margin loss, CQL.
network (L1): the `network:` config section; type cnn (default) or attention (ai/agents/networks.py)."""
import copy

import numpy as np
import torch
from torch import nn

from ai.agents.networks import build_q_network
from ai.agents.q_network import action_q_values, masked


def linear_epsilon(episode, start, end, decay_episodes):
    """ε of this episode: straight line from start to end, then stays at end (rl_equations.md, 3)."""
    if episode >= decay_episodes:
        return end
    return start + (episode / decay_episodes) * (end - start)


class DQNAgent:
    def __init__(self, env, hidden=32, dilations=(1, 2, 4, 8), gamma=0.99, lr=1e-4,
                 double=False, device="cpu", network=None):
        self.device = torch.device(device)
        network = network or {"hidden": hidden, "dilations": dilations}
        self.online = build_q_network(env, network).to(self.device)
        self.target = copy.deepcopy(self.online)
        self.target.requires_grad_(False)
        self.action_cells = torch.as_tensor(env.action_cells, device=self.device)
        self.gamma = gamma
        self.double = double   # Double DQN: online net picks the next action, target net values it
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

    def learn(self, batch, demo_batch=None, margin=0.8, margin_weight=1.0, cql_alpha=0.0):
        """One gradient step. Returns the loss value.

        batch: transitions from the replay buffer (None = demonstrations only).
        demo_batch: transitions of the rule baseline (DQfD). They get the TD loss like the
        others, plus the large-margin loss: the baseline's action must beat every other
        allowed action by at least `margin`.
        cql_alpha > 0 adds the conservative (CQL) term on every transition: a soft max of all
        allowed Q-values is pushed down and the Q of the action taken is pushed up, so actions
        never taken cannot keep high values that the max in the target would pick.
        """
        if demo_batch is None:
            parts, n_demo = batch, 0
        elif batch is None:
            parts, n_demo = demo_batch, len(demo_batch[2])
        else:
            parts = [np.concatenate([d, b]) for d, b in zip(demo_batch, batch)]
            n_demo = len(demo_batch[2])
        obs, masks, actions, rewards, next_obs, next_masks, dones, steps = (
            torch.as_tensor(x, device=self.device) for x in parts)
        rows = torch.arange(len(actions), device=self.device)

        # Prediction: Q of the action that was taken.
        q_all = action_q_values(self.online(obs), self.action_cells)
        q = q_all[rows, actions]

        # Target: reward + γ^steps × value of the best allowed next action (target network, no
        # training). steps = 1 for ordinary transitions, n for n-step returns.
        with torch.no_grad():
            next_masks[next_masks.sum(dim=1) == 0] = 1   # no next decision: open all actions
            next_q = action_q_values(self.target(next_obs), self.action_cells)
            if self.double:
                online_next = action_q_values(self.online(next_obs), self.action_cells)
                next_actions = masked(online_next, next_masks).argmax(dim=1)
                next_best = next_q[rows, next_actions]
            else:
                next_best = masked(next_q, next_masks).max(dim=1).values
            y = rewards + self.gamma ** steps * (1 - dones) * next_best

        loss = nn.functional.smooth_l1_loss(q, y)   # Huber loss

        if n_demo:
            # Large-margin loss: max over allowed a of [Q(s,a) + margin if a != a_E] - Q(s,a_E).
            demo_rows = rows[:n_demo]
            q_demo = q_all[:n_demo]
            plus = torch.full_like(q_demo, margin)
            plus[demo_rows, actions[:n_demo]] = 0.0
            best = masked(q_demo + plus, masks[:n_demo]).max(dim=1).values
            loss = loss + margin_weight * (best - q[:n_demo]).mean()

        if cql_alpha:
            cql = (torch.logsumexp(masked(q_all, masks), dim=1) - q).mean()
            loss = loss + cql_alpha * cql

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def imitation_accuracy(self, batch):
        """Share of states where the greedy action equals the stored action (the baseline's, for demos)."""
        obs, masks, actions = (torch.as_tensor(x, device=self.device) for x in batch[:3])
        with torch.no_grad():
            q = masked(action_q_values(self.online(obs), self.action_cells), masks)
            return float((q.argmax(dim=1) == actions).float().mean())