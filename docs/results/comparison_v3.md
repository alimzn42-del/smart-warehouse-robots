# Evaluation Results: RL vs Rule Baseline (`v3`)

- **Seeds:** `100..109` (10 days)
- **Model:** `ai/models/b16_g_a99s0_best.pt`

## Summary (mean ± std across seeds)

| Metric | Rule Baseline | RL (DQN-CNN) |
|---|---|---|
| Terminated days | 10 / 10 | 10 / 10 |
| Orders not delivered (total) | 0 | 0 |
| Total reward (higher better) | -97.72 ± 37.14 | -97.45 ± 36.76 |
| Orders total | 24.10 ± 5.34 | 24.10 ± 5.34 |
| Boxes delivered directly | — | — |
| Order prep time mean | 180.43 ± 39.48 s | 179.23 ± 40.45 s |
| Order prep time max | 420.48 ± 111.25 s | 426.63 ± 113.19 s |
| Storage time mean | 111.75 ± 30.54 s | 111.17 ± 29.65 s |
| Robot distance | 1802.00 ± 402.10 cells | 1796.20 ± 399.13 cells |
| Robot lock wait | 29.50 ± 13.09 s | 37.30 ± 18.58 s |
| Pickup backlog mean | 0.40 ± 0.22 boxes | 0.40 ± 0.22 boxes |
| Pickup backlog max | 4.20 ± 1.55 boxes | 4.10 ± 1.45 boxes |
| Day end time | 8402.70 ± 470.04 s | 8391.20 ± 470.31 s |

## Per-Seed Breakdown

| Seed | Rule Reward | RL Reward | Rule Prep Mean (s) | RL Prep Mean (s) | Rule Wait (s) | RL Wait (s) |
|---|---|---|---|---|---|---|
| 100 | -36.65 | -36.59 | 123.86 | 124.72 | 9 | 9 |
| 101 | -122.76 | -123.14 | 195.4 | 194.2 | 48 | 54 |
| 102 | -77.22 | -77.66 | 131.23 | 127.43 | 37 | 55 |
| 103 | -80.06 | -80.16 | 142.87 | 143.01 | 10 | 10 |
| 104 | -115.47 | -116.92 | 185.14 | 187.03 | 37 | 61 |
| 105 | -66.83 | -66.83 | 183.39 | 183.39 | 33 | 33 |
| 106 | -76.74 | -76.38 | 169.92 | 166.23 | 43 | 31 |
| 107 | -167.30 | -166.02 | 243.22 | 241.49 | 28 | 43 |
| 108 | -113.59 | -116.68 | 227.89 | 237.01 | 20 | 51 |
| 109 | -120.57 | -114.12 | 201.34 | 187.75 | 30 | 26 |
