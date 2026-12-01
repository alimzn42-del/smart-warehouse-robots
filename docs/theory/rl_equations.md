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

---

## 2. MDP

**Definition** — an MDP is the tuple `(S, A, P, R, γ)`:

- `S`: set of states.
- `A`: set of actions.
- `P(s', r | s, a)`: probability of reaching state `s'` and receiving reward `r` after taking action `a` in state `s`.
- `R`: the rewards, given by `P` (expected reward `R(s, a) = E[ r_(t+1) | s_t = s, a_t = a ]`).
- `γ`: discount factor, `0 <= γ <= 1`; `γ < 1` is required unless every episode is guaranteed to end.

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
π(a | s) = probability of choosing action a in state s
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

**Linear epsilon decay**

```
ε(e) = ε_start + (e / E_decay) * (ε_end - ε_start)   for e < E_decay
ε(e) = ε_end                                         for e >= E_decay
```

`e` is the episode index, `E_decay` the episode where decay stops.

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

**Target**

```
target = r                                    if terminated
target = r + γ * max over a' of Q(s', a')     otherwise (including truncated)
```

**Update** — move the visited cell a step of size `α` toward the target.

```
Q(s, a)  <-  Q(s, a) + α * ( target - Q(s, a) )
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

**Loss** — mean over a minibatch of `N` transitions, on the action taken only.

```
loss = (1 / N) * sum over i of  ( y_i - Q(s_i, a_i) )^2
```

The target `y_i` is treated as a constant: no gradient flows through it.

- **Replay buffer**: stores transitions `(s, a, r, s', terminated)`; training uses random minibatches to break the correlation between consecutive steps. `terminated` (not `truncated`) is stored for the target.
- **Target network**: a frozen copy of the online network used to compute `y_i`; its weights are copied from the online network every N steps.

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
