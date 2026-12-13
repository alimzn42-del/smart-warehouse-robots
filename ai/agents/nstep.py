"""n-step returns (task B16, explore): one day's 1-step transitions -> n-step transitions.

A 1-step target is r + γ·max Q(next): it leans fully on the net's estimate of the next state.
An n-step target is r_t + γ r_t+1 + ... + γ^(n-1) r_t+n-1 + γ^n·max Q(state n decisions later):
n real rewards first, then the estimate. Used by DQfD (Hester et al. 2018) for the same reason.
Each output keeps `steps` (how many rewards were summed) so the target uses γ^steps.
"""


def nstep(transitions, n, gamma):
    """transitions: [obs, mask, action, reward, next_obs, next_mask, done] of one day, in order.
    Returns [obs, mask, action, n-step reward, next_obs n later, next_mask n later, done, steps]."""
    out = []
    for t in range(len(transitions)):
        obs, mask, action = transitions[t][:3]
        total, k = 0.0, 0
        while k < n and t + k < len(transitions):
            total += gamma ** k * transitions[t + k][3]
            k += 1
            if transitions[t + k - 1][6]:          # the day ended there: nothing after it
                break
        last = transitions[t + k - 1]
        out.append([obs, mask, action, total, last[4], last[5], last[6], k])
    return out
