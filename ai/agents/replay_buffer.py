"""Replay buffer of the DQN agent (task B16): fixed-size numpy arrays, the oldest is overwritten.

Each transition keeps the action mask of its own state too: the DQfD margin loss and CQL compare
the action taken with the actions that were allowed in that state.
`steps`: how many rewards the stored reward sums (1 = ordinary transition, n = n-step return);
the target discounts the next state's value by γ^steps.
"""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, obs_shape, n_actions, seed=None):
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.masks = np.zeros((capacity, n_actions), dtype=np.int8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.next_masks = np.zeros((capacity, n_actions), dtype=np.int8)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.steps = np.ones(capacity, dtype=np.float32)
        self.pos = 0    # where the next transition is written
        self.size = 0   # how many transitions are stored
        self.rng = np.random.default_rng(seed)

    def add(self, obs, mask, action, reward, next_obs, next_mask, done, steps=1):
        i = self.pos
        self.obs[i] = obs
        self.masks[i] = mask
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.next_masks[i] = next_mask
        self.dones[i] = done
        self.steps[i] = steps
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (self.obs[idx], self.masks[idx], self.actions[idx], self.rewards[idx],
                self.next_obs[idx], self.next_masks[idx], self.dones[idx], self.steps[idx])

    def __len__(self):
        return self.size
