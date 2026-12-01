# CLAUDE.md - smart-warehouse-robots

## Project
University project (ROS 2 course + Neural Networks lab), team of 3:
Mohammed (M), Baraa (B), Ahmad (A).
A simulated warehouse with 3 TurtleBot4 robots in Gazebo. Products arrive
from a production line; robots store them on shelf slots, later retrieve
customer orders to the delivery door, and go charge when the battery is low.
A central brain decides:
1. which robot takes each task
2. which shelf slot each product goes to
These two decisions are learned with Deep RL (DQN, CNN Q-network) in a
simplified grid environment, then plugged into the ROS system.
Simulation only. Deadline: 2026-12-23.

## Final decisions (do not change them in code or in reviews)
- D1: Simulation only; no hardware.
- D2: Motion, obstacle avoidance and keepout use Nav2, not RL.
- D3: RL decides robot assignment and storage slot only; trained outside
  Gazebo in a grid env (Gymnasium API).
- D4: Retrieval is part of the task; storage decisions are judged by
  retrieval results.
- D5: Q-network is a fully convolutional CNN over the grid as a
  multi-channel image (occupancy, robots, customer, battery);
  one Q-value per cell.
- D6: Battery is a software counter. RL or rule for charging: decided in task B16.
- D7: Order generator has calm and peak periods.
- D8: Storage factors (customer grouping, pickup time, access, limited good
  slots, congestion) are state information measured by the reward.
  They must NEVER be hard-coded rules in the RL policy.
- D9: One comparison only: RL vs rule baseline
  (nearest free robot, nearest free slot).
- D10: Product/order data follows data_contract.md (graduation-line format).
- D11: Software grasp (attach/detach), no arm.
- D12: 3 robots. Fallback: 2 robots in Gazebo; grid env stays at 3.
- D13: Our own code must be understandable from inside; Nav2 nodes are
  black boxes with exact inputs, outputs, topics and key params.
- D14: Launch setup: do not press Startup; wait for "Navigation: active".
  Never reset Gazebo while navigation runs.
- D15: Scope is frozen. Flag any code that adds features outside the plan.

## Shared contracts (single source of truth)
- Layout: layout_spec.yaml (not created yet (task M3))
- Data format: data_contract.md (shared/data_contract.md)
- RL equations: docs/theory/rl_equations.md (one shared file, no second one)
Any code that reads layout or product data must read these files,
never duplicate their values as constants.

## Repo rules
- Every task has an ID (M5, B3, A4). One branch + one PR per task.
- Branch name contains the task ID.
- Each PR is reviewed by its named reviewer. Mohammed merges into main.
- Personal learning scripts stay outside the repo.
- No secrets, no large binaries, no build/log/install folders committed.

## How to review a PR
You will be given: the task ID, its "Depends on", and its "Done when" items.
- The task list lives in docs/MASTER.md (a copy; the claude.ai
  Project holds the original and it is replaced after each phase
  review). Find the task row by its ID and use its "Depends on"
  and "Done when".

1. Check out the PR branch locally; do not push to it, do not merge,
   do not approve. Only write review notes.
2. Check each "Done when" item one by one: PASS / FAIL, with evidence
   (command run + output, or file:line).
3. Run the code when the task produces runnable code. Report the exact
   commands used.
4. Check consistency with the decisions D1-D15 and the shared contracts.
5. Read the code: correctness, edge cases, naming, structure, comments,
   reproducibility (seeds, config files, no hard-coded paths).
6. Output format:
   - Summary: one paragraph, ready to merge or not.
   - Done-when table.
   - Problems, each with file:line and severity:
     BLOCKER (must fix before merge) / SHOULD FIX / NIT.
   - Questions for the author (things that look intentional but unclear).
7. Read the PR, run what can be run, and post the review on GitHub
   directly. Do not ask the reviewer to approve drafts.
8. Use "Request changes" if there is any BLOCKER or SHOULD FIX,
   otherwise "Comment". Never use "Approve", never merge, never push
   to the author's branch.
9. After posting, give the reviewer a short summary: PR number, task ID,
   review type, number of problems per severity, and the PR link.
Be strict. No praise padding. Wrong is wrong.
