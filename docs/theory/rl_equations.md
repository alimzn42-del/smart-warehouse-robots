# RL Equations

Shared record of the reinforcement-learning equations used in the project.
Phase 1 tasks B1, M1 and A2 add to this file; do not create a second one.

Notation: `s` state, `a` action, `r` reward, `s'` next state, `a'` next action,
`γ` discount factor, `α` learning rate, `ε` exploration rate.

---

## 1. Math foundations

**Expected value** — each outcome times its probability, summed.

```
E[X] = sum over x of  p(x) * x
```

**Geometric series** — an infinite series that converges when `|q| < 1`.
(`c` and `q` are used here because `a` and `r` already mean action and reward.)

```
S = c + c*q + c*q^2 + ...  =  c / (1 - q),    |q| < 1
```

**Discount horizon** — the geometric series with `c = 1`, `q = γ` gives the total weight of all future steps.
It is a rough count of how many steps ahead the agent "sees".

```
1 + γ + γ^2 + ...  =  1 / (1 - γ)

horizon ≈ 1 / (1 - γ)        γ = 0.9 -> about 10 steps,  γ = 0.99 -> about 100 steps
```

Choose `γ` so that the goal is inside the horizon from the start state.

---

## 2. MDP

**Definition** — an MDP is the tuple `(S, A, P, R, γ)`:

- `S`: set of states.
- `A`: set of actions.
- `P(s', r | s, a)`: probability of reaching state `s'` and receiving reward `r` after taking action `a` in state `s`.
- `R`: the rewards, given by `P` (expected reward `R(s, a) = E[ r_(t+1) | s_t = s, a_t = a ]`).
- `γ`: discount factor, `0 <= γ <= 1`; `γ < 1` is required unless every episode is guaranteed to end.

For every state and action, the probabilities of all outcomes add up to 1:

```
sum over s', r of  P(s', r | s, a) = 1
```

**Markov property** — the next state and the reward depend only on the current state and action, not on the history.

```
P(s_(t+1), r_(t+1) | s_t, a_t)  =  P(s_(t+1), r_(t+1) | s_0, a_0, ..., s_t, a_t)
```

Consequence: anything that changes the right decision must be part of the state.

**Interaction loop** — the agent sees the state, picks an action, the environment returns a reward and the next state.

```
s_t  ->  a_t  ->  r_(t+1), s_(t+1)
```

**Return** — sum of future rewards, each discounted by one more `γ`.

```
G_t = r_(t+1) + γ*r_(t+2) + γ^2*r_(t+3) + ...
G_t = r_(t+1) + γ * G_(t+1)
```

**Policy**

```
a = π(s)                                     deterministic policy
π(a | s) = probability of choosing action a in state s      stochastic policy
sum over a of  π(a | s) = 1
```

**Goal**

```
find π that maximizes  E[ G_t ]
```

**Action-value function (Q-value)** — expected return after taking `a` in `s`, then following `π`.

```
Q_π(s, a) = E_π[ G_t | s_t = s, a_t = a ]
```

**Greedy action**

```
best action in s = argmax over a of  Q(s, a)
```

---

## 3. Exploration

**Epsilon-greedy**

```
with probability ε      ->  random action
with probability 1 - ε  ->  argmax over a of Q(s, a)
```

The same rule written as a policy (`|A|` = number of actions; the random pick can also land on the best action):

```
π(a | s) = 1 - ε + ε / |A|     if a = argmax over a' of Q(s, a')
π(a | s) = ε / |A|             otherwise
```

Written for a single best action. With `k` tied best actions (random tie-break, as in the M1 scripts) each tied action gets `(1 - ε) / k + ε / |A|`.

**Linear epsilon decay**

```
ε(e) = ε_start + (e / E_decay) * (ε_end - ε_start)   for e < E_decay
ε(e) = ε_end                                         for e >= E_decay
```

`e` is the episode index, `E_decay` the episode where decay stops.

**Exponential epsilon decay** — multiply by `k` after each episode, never below `ε_end`.

```
ε  <-  max(ε_end, k * ε),     0 < k < 1

episodes to reach ε_end ≈ ln(ε_end / ε_start) / ln(k)
```

Example: `1.0 -> 0.05` with `k = 0.99` takes about 300 episodes.

---

## 4. Bellman optimality equation

The value of an action = reward now + `γ` × best value in the next state.

```
Q*(s, a) = E[ r_(t+1) + γ * max over a' of Q*(s_(t+1), a')  |  s_t = s, a_t = a ]
```

In a deterministic environment the expectation drops.

---

## 5. Episode end: terminated vs truncated

An episode can stop for two different reasons (Gymnasium returns them as two separate flags):

- `terminated`: the task really ended (e.g. the robot reached the shelf). There is no future, so the target is `r` only.
- `truncated`: a time limit cut the episode off. The future still exists, so the target still uses the next state.

If the time limit is part of the task itself, treat it as terminal and put the remaining time in the state.

---

## 6. Q-learning (tabular)

**Monte Carlo estimate (starting point)** — average of full returns, updated one episode at a time.
`n(s, a)` = number of times `(s, a)` was tried. It needs the episode to finish before `G` is known.

```
Q(s, a)  <-  Q(s, a) + (1 / n(s, a)) * ( G - Q(s, a) )
```

Q-learning makes three changes:

- `G` is replaced by the one-step target (bootstrapping), so there is no wait for the episode end.
- `1 / n` is replaced by a constant `α`: targets keep improving, so recent ones should weigh more, and `1 / n -> 0` would stop learning.
- Q-learning is off-policy: the target uses `max over a'`, so it learns `Q*`, while Monte Carlo averages the returns of the policy actually followed, `Q_π`.

So the learned values describe the greedy policy, not the ε-greedy policy that produced the data; consistent with the greedy runs being optimal in all 5 seeds of section 10.

**Target**

```
target = r                                    if terminated
target = r + γ * max over a' of Q(s', a')     otherwise (including truncated)
```

**TD error** — how far the target is from the current estimate.

```
δ = target - Q(s, a)
```

**Update** — move the visited cell a step of size `α` toward the target.

```
Q(s, a)  <-  Q(s, a) + α * ( target - Q(s, a) )
Q(s, a)  <-  Q(s, a) + α * δ                         same update, with the TD error
Q(s, a)  <-  (1 - α) * Q(s, a) + α * target          same update, as a weighted average
```

Only the cell of the state where the decision was made is updated; the next state's values are only read.

---

## 7. DQN

A neural network replaces the table: input = state, output = one Q-value per action.

**Target** — computed with the target network.

```
y_i = r_i                                              if terminated_i
y_i = r_i + γ * max over a' of Q_target(s'_i, a')      otherwise
```

**Loss** — mean over a minibatch of `B` transitions, on the action taken only.

```
loss = (1 / B) * sum over i of  ( y_i - Q(s_i, a_i) )^2
```

The target `y_i` is treated as a constant: no gradient flows through it.

**Link to tabular Q-learning** — if every state had its own parameter (a table), one gradient step on `1/2 * (y - Q)^2` is exactly the tabular update:

```
d/dQ [ 1/2 * (y - Q)^2 ]  =  -(y - Q)

Q  <-  Q - α * ( -(y - Q) )  =  Q + α * (y - Q)
```

This holds only for plain gradient descent with `lr = α` and the `1/2` factor. The loss above has no `1/2` and is a mean over a minibatch of `B` transitions, so one plain-SGD step on sample `i` is

```
Q_i  <-  Q_i + (2α / B) * (y_i - Q_i)
```

For a single sample (`B = 1`) it is `Q + 2α * (y - Q)`. With Adam (as in section 10) the step size is adapted per weight, so the match is only approximate.

With shared weights `θ` the step moves the weights, not one value:

```
θ  <-  θ - lr * ∇_θ loss
```

One step changes the Q-values of all similar states (generalization), not only the trained one.

- **Replay buffer**: stores transitions `(s, a, r, s', terminated)`; training uses random minibatches to break the correlation between consecutive steps. `terminated` (not `truncated`) is stored for the target.
- **Target network**: a frozen copy of the online network used to compute `y_i`; its weights are copied from the online network every C steps.

**Input encoding (grid, M1 toy MLP only)** — for the MLP of section 10, give the position as normalized coordinates, so neighbouring cells get close inputs.

```
x = ( row / (size - 1),  col / (size - 1) )
```

A flat index `row * size + col` is a bad input: on a 5x5 grid, index 4 is cell (0, 4) and index 5 is cell (1, 0) — close numbers, far cells.

The project network does not use this: per D5 it is a CNN over the grid image, with the robot position as a one-hot channel.

**Output layer** — no activation. Q-values can be negative; a ReLU there would cut them to 0.

Training is judged by agent behaviour and return, not by the loss value.

---

## 8. Evaluation helper

**Manhattan distance** — shortest number of moves on a grid with 4-direction moves (up, down, left, right) and no obstacles.

```
d = |row_1 - row_2| + |col_1 - col_2|
```

With shelves in the way the real path can be longer; then `d` is only a lower bound, not the real path length.

---

## 9. B1 toy experiment (tabular Q-learning)

**Setup**

- 3x3 grid, 4-direction moves; random start and random shelf (different cells); state = (robot_row, robot_col, shelf_row, shelf_col).
- Rewards: -1 per step; the step that reaches the shelf gives +10 instead of -1 (it replaces it, it is not added). Wall hit = stay in place, -1.
- `γ = 0.9`, `α = 0.1`, `ε` linear 1.0 -> 0.05 over the first 70% of training; 5000 episodes; seed 42.
- 50-step limit: a training cut-off only (`truncated`), not part of the task; time is not in the state. On a cut-off step the target still uses the next state; `target = r` only when the shelf is reached (`terminated`).

**How the logged numbers are computed**

- Episode return = discounted return from the first step: `G_0 = sum over t of γ^t * r_(t+1)`.
- Episode steps = number of steps taken (50 if cut off).
- Each logged value is the mean over one window of 500 consecutive episodes (first window = episodes 1-500, last = 4501-5000).

**Result**

- Avg return: -0.68 (episodes 1-500) -> 8.03 (episodes 4501-5000).
- Avg steps: 13.40 -> 2.03 (best possible average = 2.00, the mean Manhattan distance over all start/shelf pairs; the gap is due to `ε = 0.05`).
- Greedy evaluation (`ε = 0`) on all 72 start/shelf pairs: 72/72 reached, 72/72 on the shortest path.

---

## 10. M1 toy experiment (tabular Q-learning vs DQN)

**Setup**

- 5x5 grid, 4-direction moves; fixed start (0, 0), delivery door (4, 4), one keepout cell (2, 2); state = robot cell (25 states).
- Rewards: -1 per step; the step that reaches the door gives +10 instead of -1; entering the keepout gives -10. Both end the episode (`terminated`). Wall hit = stay in place, -1.
- 50-step limit = `truncated` (target still uses the next state).
- Shared settings: `γ = 0.9`; `ε` exponential 1.0 -> 0.05 with `k = 0.99` per episode (reaches 0.05 at about episode 300), applied after each episode (episode 1 uses ε = 1.0); 500 episodes.
- Q-table initialised to zeros; ties between equal Q-values broken at random (both methods).
- Seeds 0-4, run with the local script `seeds.py`.
- Computed with local scripts `~/learning/rl/q_learning.py`, `dqn.py`, `grid_env.py`, `seeds.py` (not in the repo).
- Timings on CPU, ASUS TUF A15, Ryzen 7 7435HS.
- Tabular: `α = 0.1`.
- DQN: MLP 2-64-64-4 (ReLU hidden, linear output), input = normalized (row, col); Adam, lr = 1e-3; MSE loss; replay buffer 10,000; batch 64; training starts after 500 stored transitions; one gradient step per environment step once 500 transitions are stored; target network copied every `C = 200` environment steps (counted from the first step, warm-up included); CPU.

**How the logged numbers are computed**

- Episode reward = plain (undiscounted) sum of rewards in the episode — not `G_0` as in section 9.
- Each logged value is the mean over 50 consecutive episodes.
- Best possible episode reward: shortest path = 8 steps, `7 * (-1) + 10 = 3`. There are 34 such paths (`C(8,4) - C(4,2)*C(4,2) = 70 - 36`).

**Result**

| | Tabular | DQN |
|---|---|---|
Mean ± std over seeds 0-4 (std = `np.std`, population).

| | Tabular | DQN |
|---|---|---|
| Avg reward, episodes 1-50 | -23.87 ± 0.38 | -31.10 ± 2.17 |
| Avg reward, episodes 451-500 | 2.46 ± 0.15 | 2.57 ± 0.06 |
| Greedy run (`ε = 0`) | 3.0 in 5/5 seeds | 3.0 in 5/5 seeds |
| Training time per run | ≤ 0.1 s | 4.5-6.6 s |

Per seed, first 50 / last 50:

| Seed | Tabular | DQN |
|---|---|---|
| 0 | -24.26 / 2.74 | -30.30 / 2.56 |
| 1 | -23.96 / 2.38 | -30.84 / 2.46 |
| 2 | -24.26 / 2.30 | -28.00 / 2.62 |
| 3 | -23.38 / 2.46 | -31.68 / 2.62 |
| 4 | -23.48 / 2.42 | -34.70 / 2.60 |

**Findings**

- Seed 0: tabular values on the visited path match the Bellman equation to 2 decimals, e.g. start (0, 0) = -0.43 = `-1 + 0.9 * 0.63`.
- Seed 0: tabular corners (0, 4) and (4, 0) are wrong (-0.43, -0.51; true value 4.58): rarely visited, so rarely updated.
- Seed 0: DQN generalizes: the same corners give 4.81 and 4.78. But it is less exact on the main path, e.g. (1, 1) = 0.11 vs true 1.81, diagonal to the keepout.
- Seed 0: DQN gives values to the door and keepout cells (10.47, 1.80) although no transition starts there: extrapolation from neighbours, never used.
- DQN's first 50 episodes are worse in all 5 seeds (-31.10 ± 2.17 vs -23.87 ± 0.38). A likely cause is the warm-up (no updates during the first 500 steps); not tested separately.
- Seed 0: the greedy paths differ (34 equal shortest paths); both are optimal.
- Final performance: the last-50 difference (2.57 vs 2.46) is within the seed spread; no method is better on this grid.

---

## 11. B8 grid env v1: reward

One step = one storage decision. Between decision `t` and the next one the env clock
runs second by second, and the reward of the decision is the waiting cost of those seconds:

```
r_t = - sum over seconds s in (decision t, decision t+1) of
        ( w_c * C(s) + w_b * B(s) ) / 60
```

- `C(s)`: customers waiting at the door in second `s`, counted by distinct `customer_id`
  (one person waiting for two orders counts once; contract 6.4).
- `B(s)`: boxes waiting at the pickup point in second `s`.
- `w_c = 1.0`, `w_b = 0.5` per minute (`ai/configs/env_v1.yaml`).

So `-r_t` is the weighted waiting time in minutes. The upper shelf level has no
separate penalty: it takes 10 s longer to handle, which shows up as waiting.

Grid env v2 (M13, 3 robots) uses the same reward; one step there is one decision
(storage or door box).
