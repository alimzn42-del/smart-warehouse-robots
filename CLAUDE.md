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
Simulation only. Deadline: 2026-12-30.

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
- D6: Battery is a software counter. Charging is decided by a fixed
  rule, not RL.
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
- D17: Direct delivery to a waiting customer. A box goes straight to the
  door only if its order's customer_arrived is earlier in the event list
  than its box_arrived; otherwise it is stored. Fixed rule, not an RL
  choice (RL still decides only robot and slot). Same for RL and baseline,
  grid env and ROS. Details: shared/data_contract.md, section 8.

## Shared contracts (single source of truth)
- Layout: layout_spec.yaml (shared/layout_spec.yaml, task M3, in review)
- Data format: data_contract.md (shared/data_contract.md)
- RL equations: docs/theory/rl_equations.md (one shared file, no second one)
Any code that reads layout or product data must read these files,
never duplicate their values as constants.

## Repo rules
- Every task has an ID (M5, B3, A4). One branch + one PR per task.
- Branch name starts with the task ID in capitals (B5-..., M6-...).
- Each PR is reviewed by its named reviewer. Mohammed merges every
  approved PR into main. If it is not merged within 48 h, Baraa
  merges it.
- Personal learning scripts stay outside the repo.
- No secrets, no large binaries, no build/log/install folders committed.

## How to review a PR
- The task list lives in docs/MASTER.md (a copy; the claude.ai
  Project holds the original and it is replaced after each phase
  review). Find the task row by its ID and use its "Depends on"
  and "Done when".

1. Check out the PR branch locally; do not push to it, do not merge,
   do not approve. Only write review notes.
2. Check each "Done when" item one by one: PASS / FAIL /
   NOT VERIFIABLE, with evidence (command run + output, or file:line).
3. Run the code when the task produces runnable code. Report the exact
   commands used.
4. Check consistency with the decisions D1-D15 and D17 and the shared contracts.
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

## Self-review before push or PR (for the author's own work)
Run this whenever the author asks to push, open a PR, or says
"self-review". Do not skip it.

1. Find the task ID from the branch name and read its row in
   docs/MASTER.md ("Depends on", "Done when").
2. Check every "Done when" item: PASS / FAIL / NOT VERIFIABLE, with
   evidence. Items that need a person (e.g. "explained in own words")
   are listed for the author, not marked PASS.
3. Run everything that can be run (scripts, tests, sanity checks).
   Keep the exact commands and a short summary of the output.
4. Check against decisions D1-D15 and D17 and the shared contracts. No value
   from a shared file may be copied into code as a constant.
5. Apply the same checks a reviewer would: correctness, edge cases,
   types and ranges, naming, structure, comments, reproducibility
   (seeds, config files, no hard-coded paths).
6. Check these problems, which were found in earlier reviews:
   - Two places in a file that contradict each other.
   - Rules written in the text but not enforced by validation.
   - Numbers in docs with no way to reproduce them (say how they were
     computed: settings, seed, number of runs).
   - Terms or symbols used without a definition.
   - No complete, valid example.
7. Repo hygiene:
   - Branch name starts with the task ID in capitals (B5-..., M6-...).
   - Commit messages start with the task ID.
   - git config user.email matches the author's GitHub email.
   - One task per PR. No secrets, large binaries, build/log/install
     folders, or personal learning scripts.
8. Report problems to the author with severity
   (BLOCKER / SHOULD FIX / NIT) and a short explanation of why each one
   matters. Fix only after the author agrees, and explain each fix.
9. Open the PR only when no BLOCKER or SHOULD FIX remains, or list the
   remaining ones with a reason in the PR description.
10. PR description must contain: task ID, what it adds, the "Done when"
    checklist with evidence, decisions taken, open questions, and how
    to run it.
