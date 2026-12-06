# B2 – Environment check + Nav2 depot demo: notes for the team

- Task: B2 (Baraa)
- Date: 2026-12-02
- Machine: BaraaPC: RTX 4050 Laptop GPU, 16 GB RAM, WSL2, ROS 2 Jazzy, Gazebo Harmonic
- Status: **done**: TurtleBot 4 reached a `Nav2 Goal` in the depot sim (`Feedback: reached`, 0 recoveries) with GPU rendering.

---

## 1. GPU rendering: the WSL rollback was not needed

Check which device renders Gazebo/RViz:

```bash
sudo apt install -y mesa-utils
glxinfo -B | grep -i "renderer"
```

| Result | Meaning |
|---|---|
| `D3D12 (NVIDIA ...)` | Rendering on the GPU. OK, no rollback needed. |
| `llvmpipe` | Rendering on the CPU. Roll WSL back to 2.6.3. |

Note: CUDA training on the GPU does **not** prove rendering uses the GPU. They are separate paths.

Result on BaraaPC: `D3D12 (NVIDIA GeForce RTX 4050 Laptop GPU)`, so the rollback was skipped.

---

## 2. WSL memory limit (main cause of the frozen sim)

**Symptom:** UI very slow, Real Time Factor 0.58 %, RAM and swap 100 % used, ~20 % CPU iowait.

**Cause:** WSL gets only 50 % of Windows RAM by default (8 GB of 16). Gazebo alone used ~7 GB.

**Fix:** create or edit `%USERPROFILE%\.wslconfig` on Windows (keep any existing lines):

```ini
[wsl2]
memory=12GB
swap=8GB
```

Then, in PowerShell:

```powershell
wsl --shutdown
```

Check inside Ubuntu with `free -h`: total ≈ 11Gi, swap 8.0Gi.

Result: Real Time Factor back to 100 %.

Rule: give WSL the most you can, but leave ~4 GB for Windows.

---

## 3. Gazebo memory keeps growing during a session

| Process | t = 23 min | t = 28.5 min | Change |
|---|---|---|---|
| `gz sim -s` (server) | 3.56 GB | 4.26 GB | +0.70 GB |
| `gz sim -g` (GUI) | 1.95 GB | 2.22 GB | +0.27 GB |

- About **+1 GB every 5 minutes**. An earlier run reached ~8 GB for the server after ~1 h.
- Only two measurements so far, but the growth most likely continues.
- Likely cause (**not confirmed**): the TB4 RGB-D camera rendering (`bridge_gz_ros_camera_depth` is running).

**For now:** restart the sim after ~30 min of continuous work. Warning sign: the Real Time Factor drops and does not come back to 100 %.

**Later (for phase-review):** our project does not need the camera. Remove it from our robot in our own launch (B5), then re-measure (M11). This matters 3× with 3 robots.

Measure with:

```bash
free -h
ps -eo pid,rss,etime,args --sort=-rss | head -4
```

---

## 4. Start-up procedure (addition to D14)

```bash
ros2 launch nav2_bringup tb4_simulation_launch.py headless:=False
```

1. **As soon as the map appears in RViz, set the initial pose right away** with `2D Pose Estimate`.
   - Depot TB4 spawn: the robot sits between the two H-shaped beams. Click between them and drag **to the right** (+x in the default RViz view).
   - Check: the red laser points must sit on the black walls. If not, set the pose again.
2. Wait for `Navigation: active` in the Nav2 panel.
3. Do **not** press `Startup` (D14). Do **not** reset Gazebo while navigation runs (D14).

**Why the pose must come immediately:**
`lifecycle_manager_navigation` activates the Nav2 nodes one by one, in order.

- `controller_server` (local costmap, `odom` frame) activates without a pose.
- `planner_server` (global costmap, `map` frame) needs `map -> odom`, which AMCL publishes only after it gets an initial pose. If the pose comes too late, it times out.
- Bring-up stops there. Everything after it stays `inactive`, including `bt_navigator`, so goals are ignored.

**Symptom:** `Navigation: inactive` while `Localization: active`, and the `Startup` button becomes enabled.

**Diagnose:**

```bash
for n in controller_server smoother_server planner_server route_server behavior_server velocity_smoother collision_monitor bt_navigator waypoint_follower docking_server; do echo -n "$n: "; ros2 lifecycle get /$n; done
```

The first node that is not `active` is where bring-up stopped.

Observed on BaraaPC: `controller_server` and `smoother_server` active; `planner_server` and everything after it inactive.

**Fix:** full restart (section 5), then set the initial pose right away.

---

## 5. Other gotchas

- **`ros2 node list` shows only 1–2 nodes:** the daemon is stale. Use `ros2 node list --no-daemon`, or run `ros2 daemon stop; ros2 daemon start`.
- **Stopping the launch:** use `Ctrl+C`, never `Ctrl+Z`.
  - `Ctrl+Z` freezes the processes (state `T` in `ps`). They stay in RAM and the windows stay open.
  - Clean up with:
    ```bash
    ps aux | grep -E "gz sim|rviz2|component_container|parameter_bridge" | grep -v grep
    kill -9 <PIDs>
    pkill -9 -f "ros2 launch"
    ```
  - Zombies (state `Z`) disappear once their parent `ros2 launch` is killed.
- **RViz tools:** after each use, RViz switches back to `Move Camera`. Click `Nav2 Goal` before every goal, and check that the status-bar text at the bottom left has changed.
- **RViz view:**
  - Left-drag rotates the view.
  - `Views` panel → `Zero` resets it.
  - Set `Scale` ≈ 40 and `X` ≈ 8 so the depot map fills the screen.
- **Gazebo:**
  - Find the robot: `Entity Tree` → right-click the robot → `Move to`.
  - Right-click → `View` → `Frames` shows the axes: red = x = forward, green = y = left, blue = z = up.

---

## 6. For Ahmad (A1: same task on his machine)

1. Check the renderer (section 1).
2. Check WSL memory with `free -h`. If total ≈ half of the PC's RAM, apply section 2.
3. Launch, then set the initial pose immediately (section 4).
4. Send a `Nav2 Goal`. Done when the Nav2 panel shows `Feedback: reached`.
5. Use `Ctrl+C` to stop, and restart the sim after ~30 min (section 3).

---

## 7. Concepts covered in B2

- **Gazebo / Nav2 / RViz:** Gazebo is the world (robot, sensors, physics). Nav2 decides. RViz displays what the robot believes and sends goals and the initial pose. Nav2 does not know whether the robot is simulated or real.
- **Localization:**
  - `map_server` publishes `/map`.
  - AMCL compares `LaserScan` with the map. Particles are pose guesses; bad ones are dropped.
  - `2D Pose Estimate` gives AMCL its starting point.
- **TF:** frame chain `map -> odom -> base_link -> laser`.
  - `map -> odom` from AMCL (correction of wheel drift)
  - `odom -> base_link` from the simulator (wheel odometry)
  - `base_link -> laser` from `robot_state_publisher` (fixed)
- **Goal flow:** `RViz Nav2 Goal -> bt_navigator -> planner_server (path) -> controller_server (velocity) -> velocity_smoother -> collision_monitor -> Gazebo`. `behavior_server` runs recoveries.
- **Lifecycle:** Nav2 nodes go unconfigured → inactive → active. The lifecycle manager activates them in order and stops at the first failure.

---

## 8. For the phase report / phase-review

1. **B2 deviation:** the WSL rollback to 2.6.3 was skipped because GPU rendering was verified (`D3D12`).
2. **Proposed addition to D14:** set the initial pose immediately after launch, otherwise bring-up stops at `planner_server`.
3. **Gazebo memory growth (~1 GB / 5 min):**
   - Remove the camera from our robot in B5.
   - Re-measure in M11 (1, 2, 3 robots).
   - Restart the sim every ~30 min until then.
4. **WSL memory setting:** every member should check `.wslconfig` before phase 3 (3 robots).
