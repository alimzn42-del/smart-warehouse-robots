# RL Equations

Shared record of the reinforcement-learning equations used in the project.
Phase 1 tasks B1 and M1 add to this file; do not create a second one.

Notation: `s` state, `a` action, `r` reward, `s'` next state, `a'` next action,
`γ` discount factor, `α` learning rate, `ε` exploration rate.

---

## 1. Math foundations

**Expected value** — each outcome times its probability, summed.

```
E[X] = sum over x of  p(x) * x
```

**Geometric series** — finite sum when `-1 < r < 1`.

```
S = a + a*r + a*r^2 + ...  =  a / (1 - r)
```

---

## 2. MDP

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
Q_π(s, a) = E[ G_t | s_t = s, a_t = a, then follow π ]
```

**Greedy action**

```
best action in s = argmax over a of  Q(s, a)
```

**Markov property** — the next state depends only on the current state and action, not on the history.
Anything that changes the right decision must be part of the state.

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
Q*(s, a) = E[ r + γ * max over a' of Q*(s', a') ]
```

In a deterministic environment the expectation drops.

---

## 5. Q-learning (tabular)

**Target**

```
target = r                                    if s' is terminal
target = r + γ * max over a' of Q(s', a')     otherwise
```

**Update** — move the visited cell a step of size `α` toward the target.

```
Q(s, a)  <-  Q(s, a) + α * ( target - Q(s, a) )
```

Only the cell of the state where the decision was made is updated; the next state's values are only read.

---

## 6. DQN

A neural network replaces the table: input = state, output = one Q-value per action.

**Loss** — on the action taken only.

```
loss = ( target - Q(s, a) )^2
target = r + γ * max over a' of Q_target(s', a')     (r only if terminal)
```

- **Replay buffer**: stores transitions `(s, a, r, s', done)`; training uses random batches to break the correlation between consecutive steps.
- **Target network**: a frozen copy of the online network used to compute the target; its weights are copied from the online network every N steps.

Training is judged by agent behaviour and return, not by the loss value.

---

## 7. Evaluation helper

**Manhattan distance** — shortest number of moves on an obstacle-free grid.

```
d = |row_1 - row_2| + |col_1 - col_2|
```

---

## 8. B1 toy experiment (tabular Q-learning)

- 3x3 grid; random start and random shelf (different cells); state = (robot_row, robot_col, shelf_row, shelf_col).
- Rewards: -1 per step, +10 on reaching the shelf; wall hit = stay in place, -1.
- `γ = 0.9`, `α = 0.1`, `ε` linear 1.0 -> 0.05 over 70% of training; 5000 episodes; max 50 steps; seed 42.
- Result: avg return -0.68 -> ~8.0; avg steps 13.4 -> 2.03 (best possible average = 2.00, gap due to `ε = 0.05`).
- Greedy evaluation on all 72 start/shelf pairs: 72/72 reached, 72/72 on the shortest path.
