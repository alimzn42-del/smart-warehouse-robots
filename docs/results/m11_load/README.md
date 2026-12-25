# M11: load with 1, 2 and 3 robots, and TF check

Measured on MohammedPC (Ryzen 7 7435HS, 16 threads; WSL2 limit 10 GB), 2026-12-24.
One run per robot count, without the Gazebo window and without the brain. Each robot drives
between two shelves in its own part of the map. CPU and RAM are those of the whole WSL machine.

Reproduce (ROS and `ros2_ws/install` sourced, no simulation running):
`python3 scripts/sim/measure_load.py N`

## Load
| Robots | Phase | CPU mean | CPU max | RAM mean | Real time factor | Goals reached / failed |
|---|---|---|---|---|---|---|
| 0 | before the start | 0.6% | 1.4% | 1.2 GB | - | - |
| 1 | idle | 12.5% | 13.7% | 2.07 GB | 1.0 | - |
| 1 | driving | 14.0% | 17.3% | 2.10 GB | 1.0 | 6 / 0 |
| 2 | idle | 25.8% | 28.1% | 2.34 GB | 1.0 | - |
| 2 | driving | 29.4% | 32.3% | 2.41 GB | 1.0 | 15 / 0 |
| 3 | idle | 33.5% | 42.5% | 2.62 GB | 0.99 | - |
| 3 | driving | 40.6% | 47.3% | 2.73 GB | 0.99 | 19 / 0 |

idle = 60 s, driving = 180 s, real time. All samples: `robots_N.csv`.

## TF
Every robot has its own `map -> odom -> base_link` on `/robotN/tf`; the common `/tf` is empty.
After driving, the position from TF was compared with the true position in Gazebo. The error is
17 to 35 mm for every robot, so all robots use the same map and the same zero (D24).
Values: `tf_check.csv`.

## Known problem: the start can hang
One of two starts with 3 robots never became ready (300 s): Nav2 of robot3 was not loaded.
Log: `failed to send response to /robot3/nav2_container/_container/load_node (timeout)`.
It is the lost-answer problem of `docs/tasks/M2_tb4_sim_fix_notes.md`. `/dev/shm` had 116 entries
after that run. The next start worked after removing the Fast DDS files there; one run does
not prove that this was the cause.

With no ROS process running:
`ros2 daemon stop; rm -f /dev/shm/fastrtps_* /dev/shm/sem.fastrtps_*`

## Limits
- The brain always reads all robots of `robots.yaml`. With `robot_count` below 3 it waits forever.
- Not measured here: the Gazebo window, the brain, the battery node (A6).
