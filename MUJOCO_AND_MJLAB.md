# How `mjlab` Works — and How MuJoCo Fits Into Robotics & Microduck

When you train a Microduck skill with `microduck_rl` (or our [Thin Books task](./GUIDE.md)), you're standing on a stack of four distinct layers: **MuJoCo** (the physics engine), **MuJoCo Warp** (the GPU backend), **`mjlab`** (the RL environment framework), and **`rsl_rl`** (the PPO training algorithm).

This guide explains how each piece works, how `mjlab` compares to other simulators, and how MuJoCo is used across the entire robotics lifecycle — from CAD design to GPU training to testing your real robot's firmware.

---

## 1. What MuJoCo Actually Is (and Its Three Core Primitives)

**MuJoCo** (*Multi-Joint dynamics with Contact*) is an open-source, deterministic rigid-body physics engine built specifically for robotics and biomechanics. Compared to game physics engines, it excels at **articulated joint trees** (legs, arms, necks, linkages) and **stable multi-point contact** (feet pushing off floors, grippers grasping objects).

Almost every MuJoCo workflow — whether C++, Python, GPU, or WebAssembly — revolves around three objects:

| Primitive | Role | Microduck Example |
| :--- | :--- | :--- |
| **MJCF XML & `MjSpec`** | The **editable blueprint** of a world: rigid bodies, masses/inertias, joints, collision meshes (convex hulls), sites, sensors, and actuators. `MjSpec` is MuJoCo's programmatic spec API for modifying a scene in Python *before* compiling it. | CAD exported from Onshape → `robot_allcollisions.xml`. Then Python uses `MjSpec` to add thin books (`ThinBooksTerrainCfg`), soften box contact springs (`_soften_terrain_contacts`), inject ±1° servo backlash (`add_backlash.py`), or spawn 4 ducks in one room (`duck-body`). |
| **`MjModel`** | The **compiled, immutable physics model** produced by `spec.compile()`. Holds static parameters: link masses, joint ranges, timestep (`0.005 s`), solver iteration counts, and geom shapes. | Compiled once at startup (either on CPU, or copied to GPU memory for MuJoCo Warp). |
| **`MjData`** | The **live mutable state** at one instant in time: joint positions (`qpos`), joint velocities (`qvel`), actuator commands (`ctrl`), active contacts, and sensor outputs (`sensordata`). | Calling `mujoco.mj_step(model, data)` advances physics forward by one timestep (`dt = 5 ms`). |

### How MuJoCo Is Used Across Robotics (Microduck Uses All 5!)

People often think of MuJoCo as "just an RL simulator," but in modern robotics it shows up at **five different stages** of the same robot's life:

1. **Mechanical & Kinematics Verification (CPU MuJoCo):** Before training or manufacturing, engineers check total mass, center of mass (CoM), joint sign conventions, self-collisions, and whether target poses (standing, sitting) are stable equilibria under gravity.
2. **Massively Parallel GPU RL Training (`mjlab` + MuJoCo Warp):** Running thousands of randomized copies of the robot simultaneously on a GPU to collect tens of millions of timesteps of walking/recovery experience in minutes.
3. **Sim-to-Sim Deployment Rehearsal (`scripts/infer_policy.py`):** Running the **exported `.onnx` neural network** inside standard **CPU MuJoCo** (with BAM servo physics and command delay) controlled by your keyboard — catching normalization, sign, or stability bugs before risking real Dynamixel gears.
4. **Software-in-the-Loop (SITL) Digital Twin (`uv run duck-body` / `scripts/duck-sim`):** Running Microduck's **exact production Rust `robotd` daemon** (the real 50 Hz loop, JSON-RPC API, fall detection, safety clamps, odometry, camera/ToF) connected over TCP to a MuJoCo duck body! Only the motor bus is replaced; every other daemon behaves identically to hardware.
5. **In-Browser Interactive Sandbox (`pollen-robotics/microduck-simulator`):** MuJoCo compiled to **WebAssembly (WASM)** paired with `onnxruntime-web`, running the exact same ONNX policies at 50 Hz directly inside a web browser.

---

## 2. Where `mjlab` Fits in the GPU Simulator Landscape

Standard CPU MuJoCo (`import mujoco`) is gold-standard `float64` physics and steps one Microduck in ~37 µs — fast enough for real-time rehearsal, **not** fast enough when PPO needs 100+ million environment steps to learn a robust bipedal gait under heavy domain randomization.

To get **1,024–4,096 robots stepping simultaneously on one GPU**, there are three major approaches in robotics today:

| Framework | Physics Engine | Compute Stack | Pros & Tradeoffs |
| :--- | :--- | :--- | :--- |
| **CPU MuJoCo** (`import mujoco`) | MuJoCo C (`float64`) | CPU threads | Highest numerical precision, instant startup, best for 1–16 robots, `infer_policy.py`, and `duck-body`. Too slow for large PPO runs. |
| **MJX / MuJoCo Playground** (`mujoco.mjx`) | MuJoCo re-implemented in JAX | JAX / XLA (GPU & TPU) | Great for JAX/Flax RL (`jax.vmap` + `jax.lax.scan`) and differentiable physics; requires a JAX RL stack and XLA compile times. |
| **NVIDIA Isaac Lab** | PhysX / Newton (Omniverse) | PyTorch + CUDA | Pioneered the clean **Manager-Based RL API** (modular observations, rewards, events, curricula) + rich RTX visuals, but carries heavier Omniverse/USD dependencies and uses PhysX rather than MuJoCo physics. |
| **`mjlab`** (`mujocolab/mjlab`) | **MuJoCo Warp** (`mujoco_warp`) | **PyTorch + NVIDIA Warp (CUDA)** | **Best of both worlds for Microduck:** adopts Isaac Lab's clean Manager-Based RL API, runs native MuJoCo physics on CUDA GPUs via NVIDIA Warp with **zero-copy GPU tensors into PyTorch (`rsl_rl`)**, installs cleanly with `uv sync`, and shares the exact same MJCF/MjSpec assets as CPU MuJoCo! |

**Why `mjlab` shines on your Linux Blackwell GPU:** NVIDIA Warp (`warp-lang==1.12.0`) JIT-compiles MuJoCo's physics kernels straight to native CUDA for your GPU (`sm_120`), stepping thousands of `MjData` worlds in parallel in GPU VRAM and handing `qpos`/`qvel`/contact tensors directly to PyTorch PPO (`rsl_rl`) without copying back and forth over PCIe.

---

## 3. End-to-End Architecture: From CAD to Your Real Microduck

```text
  Onshape CAD (weighed masses & joints)
       │  onshape-to-robot + derive_variant.py
       ▼
  MJCF XML (robot_walk.xml / robot_allcollisions.xml)
       │
       ▼  MjSpec (procedural edits: ThinBooksTerrainCfg, _soften_terrain_contacts, BAM motors)
  ┌────────────────────────────────────────────────────────────────────┐
  │  mjlab ManagerBasedRlEnv  (2,048–4,096 parallel envs on GPU)       │
  │                                                                    │
  │  • TerrainGeneratorCfg ── builds 10×20 grid of flat & book tiles   │
  │  • FrictionDRBamActuator ─ XL330 voltage/back-EMF/friction + delay │
  │  • ObservationManager ──── 65D Actor (noisy) vs Privileged Critic  │
  │  • CommandManager ──────── twist(3), head(4), body(6), mouth(1)    │
  │  • RewardManager ───────── tracking + foot clearance - penalties   │
  │  • EventManager ────────── CoM / mass / friction / push DR         │
  │  • TerminationManager ──── fell, nan_state, time_out               │
  │  • CurriculumManager ───── terrain_levels (4mm→24mm), weight ramps │
  │                          ▲                │                        │
  │                    actions (15D)     obs/rewards (zero-copy GPU)   │
  │                          │                ▼                        │
  │               MuJoCo Warp (200 Hz)   rsl_rl PPO (50 Hz policy)     │
  └────────────────────────────────────────────────────────────────────┘
       │
       ▼  uv run scripts/export.py  (bakes running obs normalizer + layout metadata!)
  thin_books_walk.onnx  (65D input → 15D joint targets)
       │
       ├──► CPU MuJoCo Rehearsal (`scripts/infer_policy.py` + BAM M6 + delay)
       ├──► Full Daemon SITL (`uv run duck-body` + Rust `robotd --sim`)
       └──► Physical Microduck RK3566 (`robotctl policy load walk ...`) @ 50 Hz
```

---

## 4. Inside `mjlab`: How Each Manager Maps to `microduck_thin_books_env_cfg.py`

In `mjlab`, you almost never write a monolithic `step()` function by hand. Instead, you assemble a declarative **`ManagerBasedRlEnvCfg`** dataclass composed of pluggable **Managers**. Every control tick (50 Hz = every `20 ms`), `mjlab` runs this exact pipeline across all `N` parallel GPU environments simultaneously:

### A. Control Rate vs. Physics Rate (Decimation)
- **Physics timestep:** `dt = 0.005 s` (**200 Hz**) — fine enough for stiff foot-floor contacts and Dynamixel actuator integration.
- **Decimation:** `4` physics substeps per policy step → policy runs at **50 Hz** (`0.020 s`), matching `robotd`'s exact 50 Hz loop on Microduck's RK3566.
- At every 5 ms physics substep, the **Actuator Model** recalculates real motor torque from the policy's held target position!

### B. Scene, Terrain & Sensors (`SceneCfg`)
- **`EntityCfg` (`MICRODUCK_WALK_ROBOT_CFG`):** Loads `robot_walk.xml` via `MjSpec`, configures initial pose/height, collision rules, and attaches the BAM actuator group.
- **`TerrainGeneratorCfg`:** Calls each `SubTerrainCfg.function(difficulty, spec, rng)` (like our [`ThinBooksTerrainCfg`](./thin_books_terrain.py)) across a `10 rows × 20 cols` grid where `row 0` is easiest (`difficulty = 0.0`, 4 mm magazines) and `row 9` is hardest (`difficulty = 1.0`, 24 mm hardcovers).
- **`spec_fn = _soften_terrain_contacts`:** Runs on the assembled `MjSpec` right before compilation, softening terrain box `solref` (`0.02 → 0.04 s`) so sharp book edges don't create NaN contact explosions.
- **Sensors:**
  - `feet_ground_contact` (`ContactSensorCfg`): tracks left/right foot net ground force and **air time**.
  - `self_collision` (`ContactSensorCfg`): detects legs colliding with the trunk/battery holder.
  - `foot_height_scan` (`TerrainHeightSensorCfg`): casts rays directly downward around each foot site (`left_foot`, `right_foot`) to measure true height **above whatever book or floor is underneath that foot** — this is what drives `foot_clearance` and `foot_swing_height`!

### C. Actuators: Why Microduck Uses BAM Instead of Ideal PD Motors
Standard MuJoCo XML `<position>` actuators behave like idealized springs (`tau = kp*(q_des - q) - kd*qdot`). On a tiny 800 g biped driven by Dynamixel XL330 servos, that idealization causes massive sim-to-real failure because real servos suffer from:
- Voltage-limited torque & back-EMF speed droop,
- Shared battery voltage sag under heavy multi-joint load,
- Gearbox Coulomb/Stribeck stiction (different between the 5 metal-gear `xl330m288t-MG` joints and 10 plastic-gear `xl330` joints!),
- Firmware communication & command delay (**3–6 physics steps = 15–30 ms**).

In `microduck_rl`, [`FrictionDRBamActuator`](https://github.com/pollen-robotics/microduck_rl/blob/develop/src/mjlab_microduck/actuator/friction_dr_bam.py) (built on Rhoban's **BAM** library) intercepts `edit_spec()` to convert the MuJoCo joints into raw torque motors, then computes the real XL330 voltage/friction equation on the GPU every 5 ms substep. When you rehearse in CPU MuJoCo via `scripts/infer_policy.py`, `load_mujoco_with_bam()` mirrors the **exact same BAM equations and 3–6 step delay** on CPU!

### D. Asymmetric Actor-Critic Observations (`ObservationManager`)
PPO trains two neural networks — an **Actor** (the policy you deploy) and a **Critic** (the value function used only during training):
- **Actor (65 dimensions — deployed to Microduck):**
  - Only noisy, delayed sensor signals available on the real robot: IMU `projected_gravity` (3) and `base_ang_vel` (3) with random mounting-angle DR + 0–20 ms delay, encoder-biased `joint_pos` (15), 1-step-delayed `joint_vel` (15), `last_action` (15), plus the 14D command block `[twist(3), head_pose(4), body_pose(6), mouth(1)]`.
- **Critic (privileged — training only):**
  - Gets everything the actor sees *without* noise/bias, **plus** simulator-only ground truth: true `base_lin_vel`, `foot_contact_forces`, `foot_height`, and `foot_air_time`.
  - Why? Because knowing the exact height above a book edge helps the critic judge whether a step was good or bad much faster, which gives the blind 65D actor dramatically cleaner learning gradients!

### E. Commands, Rewards & Sign Conventions (`CommandManager`, `RewardManager`)
- **`CommandManager`** samples desired `[vx, vy, vyaw]`, 4D `head_pose`, 6D `body_pose`, and 1D `mouth` targets every few seconds (including dedicated `standing_envs` zero-command buckets and `turn_in_place` buckets so the robot learns to stand calmly and spin cleanly).
- **`RewardManager`** sums weighted `RewardTermCfg` functions each step.
  - **Tracking & gait shaping (positive):** `track_linear_velocity`, `track_angular_velocity`, `upright`, `air_time`, `pose`, `head_pose_tracking`, `mouth_tracking`.
  - **Obstacle clearance & smoothness (negative penalties):** `foot_clearance`, `foot_swing_height` (penalize feet dragging below `target_height = 0.032 m`), `action_rate_l2`, `foot_slip`, `self_collisions`, `dof_pos_limits`.
  - **Critical `mjlab_microduck` sign check:** Stock `mjlab` cost functions return `≥ 0` and take a **negative** weight (`-1.0`), whereas some custom microduck functions self-negate (`≤ 0`) and take a **positive** weight. Always verify in logs/W&B that every penalty's logged `Episode_Reward/<term>` is `≤ 0`!

### F. Domain Randomization (`EventManager`) & Curricula (`CurriculumManager`)
- **`EventManager`** runs hooks at `startup` (e.g., `dr.pseudo_inertia` scaling mass & inertia ±5%), `reset` (e.g., non-accumulating trunk & head CoM shifts, BAM friction scaling, joint armature scaling, foot friction), and `interval` (random horizontal velocity pushes every 3–6 s). This forces the policy to become robust to real-world manufacturing tolerances and slippery book covers.
- **`CurriculumManager`** adapts difficulty as the policy improves:
  - `terrain_levels`: environments where Microduck walks far without falling move UP a row in the `10×20` terrain grid (thicker books); environments that fall move DOWN a row.
  - `action_rate_weight` / `com_range` / `head_pose_range`: stage-wise step functions (`step = iteration × 24`).
  - When warm-starting from a pre-trained walking checkpoint, we collapse the inherited flat-walk curricula to their final stage and pass **`MICRODUCK_WARM_START=1`** so `mjlab` resets the step counter to `0` instead of jumping your new smoothness ramp straight to the end!

### G. Terminations (`TerminationManager`)
- `fell`: trunk tilts past threshold (resets episode, signals `terrain_levels` to demote).
- `time_out`: episode reaches max length cleanly (bootstrapped properly by PPO, not treated as a failure).
- `nan_state`: catches any numerical contact blowup immediately and resets that single environment before a `NaN` can enter the PPO batch and ruin network weights.

---

## 5. Why `scripts/export.py` Matters (The Sim-to-Real Contract)

During `mjlab` training, `rsl_rl` tracks a running mean and standard deviation of every one of the 65 observation dimensions (`obs_normalization=True`). During `uv run play`, the runner applies that normalizer automatically.

When you deploy to Microduck's Rust runtime (`robotd`), `robotd` feeds **raw physical units** (radians, rad/s, m/s) straight into ONNX Runtime. That is why **`uv run scripts/export.py`** wraps the normalizer directly inside the exported `.onnx` computation graph (`actor(normalizer(obs))`) and stamps critical metadata into the file:
- `layout = "mouth-v1"` — verified by `robotd` so a mismatched joint order or observation width is refused safely before moving a motor.
- `mouth = "robot"` — tells `robotd` to drive the beak servo directly for quacks/emotions rather than letting the walking network flap the beak.

---

## 6. Quick Mental Cheat Sheet

| Term | One-Line Summary |
| :--- | :--- |
| **MuJoCo** | The underlying rigid-body + contact physics engine (`MjSpec` → `MjModel` + `MjData`). |
| **MuJoCo Warp** | GPU-accelerated MuJoCo via NVIDIA Warp; steps 1,000–4,096 worlds in parallel with zero-copy PyTorch tensors. |
| **`mjlab`** | Lightweight, Isaac-Lab-style manager-based RL framework built directly on MuJoCo + MuJoCo Warp. |
| **`rsl_rl`** | The PyTorch PPO reinforcement learning library that trains Microduck's 512-256-128 MLP actor/critic inside `mjlab`. |
| **BAM** | Rhoban's physics-fitted Dynamixel XL330 actuator model (voltage, back-EMF, stiction, battery sag) shared by GPU training and CPU rehearsal. |
| **`infer_policy.py`** | Single-robot CPU MuJoCo + BAM + ONNX rehearsal script to verify a policy with your keyboard before touching hardware. |
| **`duck-body` / `duck-sim`** | MuJoCo physics body served over TCP to Microduck's real Rust `robotd` daemon for full software-in-the-loop testing. |
| **`robotd`** | The real 50 Hz Rust control loop on Microduck's RK3566 that loads your exported `.onnx` policies and runs them on physical servos. |
