# Evaluation Results: RL vs Rule Baseline (`v3_crushing`)

- **Seeds:** `100..109` (10 days)
- **Model:** `ai/models/b16_g_a99s0_best.pt`

## Summary (mean ± std across seeds)

| Metric | Rule Baseline | RL (DQN-CNN) |
|---|---|---|
| Terminated days | 10 / 10 | 10 / 10 |
| Orders not delivered (total) | 0 | 0 |
| Total reward (higher better) | -508.91 ± 294.33 | -512.82 ± 293.25 |
| Orders total | 44.00 ± 7.66 | 44.00 ± 7.66 |
| Boxes delivered directly | — | — |
| Order prep time mean | 594.96 ± 329.46 s | 593.95 ± 320.55 s |
| Order prep time max | 1687.08 ± 977.62 s | 1812.02 ± 1159.73 s |
| Storage time mean | 312.90 ± 112.64 s | 320.06 ± 120.71 s |
| Robot distance | 3015.30 ± 459.76 cells | 3018.20 ± 465.88 cells |
| Robot lock wait | 69.70 ± 30.04 s | 75.30 ± 27.03 s |
| Pickup backlog mean | 2.66 ± 1.61 boxes | 2.64 ± 1.56 boxes |
| Pickup backlog max | 14.00 ± 5.33 boxes | 13.90 ± 4.53 boxes |
| Day end time | 9044.10 ± 428.97 s | 9054.30 ± 422.83 s |

## Per-Seed Breakdown

| Seed | Rule Reward | RL Reward | Rule Prep Mean (s) | RL Prep Mean (s) | Rule Wait (s) | RL Wait (s) |
|---|---|---|---|---|---|---|
| 100 | -255.57 | -248.71 | 314.63 | 305.15 | 48 | 42 |
| 101 | -973.91 | -911.09 | 1108.28 | 978.3 | 119 | 129 |
| 102 | -444.94 | -454.18 | 558.53 | 582.43 | 73 | 102 |
| 103 | -248.55 | -266.56 | 277.19 | 291.77 | 72 | 64 |
| 104 | -551.68 | -591.95 | 666.79 | 741.62 | 98 | 72 |
| 105 | -563.91 | -551.34 | 729.56 | 703.56 | 26 | 56 |
| 106 | -185.90 | -187.91 | 229.53 | 233.65 | 58 | 69 |
| 107 | -908.59 | -955.52 | 1007.43 | 1074.86 | 63 | 48 |
| 108 | -757.77 | -772.11 | 842.53 | 825.94 | 104 | 99 |
| 109 | -198.27 | -188.81 | 215.13 | 202.21 | 36 | 72 |
