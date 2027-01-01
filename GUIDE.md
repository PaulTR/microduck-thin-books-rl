# Training a Custom RL Skill for Microduck: Walking Over Thin Books

This guide walks you end-to-end through authoring, training on your **Linux NVIDIA GPU laptop (Blackwell / RTX 50-series)** (with optional Hugging Face Jobs cloud fallback), rehearsing in MuJoCo, exporting to ONNX, and deploying a **custom bipedal RL policy** to your physical Microduck — **without** going through the Arena.

We use **"walking cleanly over scattered thin books (4 mm → 24 mm)"** as a concrete, worked project, and every file in this folder (`thin_books_terrain.py`, `microduck_thin_books_env_cfg.py`, `install_into_microduck_rl.py`) is ready to drop straight into [`../official/microduck_rl`](../official/microduck_rl).

> **Want to understand how `mjlab` and MuJoCo work under the hood first?** Read **[MUJOCO_AND_MJLAB.md](./MUJOCO_AND_MJLAB.md)** for a full architectural breakdown of MuJoCo, MuJoCo Warp, `mjlab`'s managers, BAM actuators, and the sim-to-real pipeline.

---

## 1. Physics Reality Check First (Why Thin Books Are a Great Skill)

Before writing a single reward term, check Microduck's physical scale (from `official/microduck_rl/AGENTS.md`):
- **Height & mass:** ~25 cm tall, ~800 g, with 15 Dynamixel XL330 servos (5 metal-gear `xl330m288t-MG` on `hip_pitch`, `knee`, `neck_pitch`; 10 plastic-gear `xl330` elsewhere).
- **Normal flat-ground foot lift:** only **~1.0–2.0 cm** (`foot_clearance` target is `0.020 m`).
- **What happens on a real floor with a paperback/hardcover book (1.2–2.2 cm)?** The stock flat-walk policy clips the front toe on the book's sharp vertical edge and trips forward, or stalls when one foot lands 1.8 cm higher than the other!
- **Why this works with zero hardware changes:** Microduck's policy uses **proprioception only** (65D actor observation: IMU gravity/gyro, 15 joint angles/velocities, previous actions, and commands — no camera inside the 50 Hz RL loop). A robust blind high-clearance stepping gait with terrain-height curriculum learns to lift its swing foot ~3.2 cm, recover smoothly from unexpected early foot contact on a book top, and step down without pitching over!

---

## 2. How `microduck_rl` Policies Fit Your Physical Robot

Never break these 5 sim-to-real invariants documented in [`official/microduck_rl/AGENTS.md`](../official/microduck_rl/AGENTS.md):

1. **Shared 65D → 15 `mouth-v1` Contract:** Every modern Microduck policy takes the exact same 65-dim observation vector (51D proprioception + 3D twist + 4D head pose + 6D body pose + 1D mouth command) and outputs 15 joint targets. Building on `make_microduck_velocity_env_cfg()` preserves this contract automatically so `robotd` can hot-swap your policy cleanly.
2. **BAM Voltage-Controlled Actuators + Command Delay:** At 800 g, Dynamixel XL330 back-EMF, Coulomb/Stribeck friction, battery sag, and 15–30 ms command delay are most of the sim-to-real gap. Never build a standalone MuJoCo env with ideal PD motors — inherit `MICRODUCK_WALK_ROBOT_CFG`.
3. **Baked Observation Normalization:** Always export ONNX via `uv run scripts/export.py` (never convert a `.pt` checkpoint by hand, or the deployed robot will see unnormalized observations and thrash!).
4. **Softened Box Terrain Contacts:** Sharp vertical book edges create huge contact-normal spikes in MuJoCo Warp unless you apply `_soften_terrain_contacts` (`solref=[0.04, 1.0]`), raise `nconmax=200`, and raise solver `iterations=30`.
5. **Warm-Starting vs Resuming (`MICRODUCK_WARM_START=1`):** Training a great bipedal walk from scratch takes 3,500–5,000 iterations. Starting from Pollen Robotics' published walking checkpoint (`hf://pollen-robotics/microduck-training/bundles/velocity2/441tzs6d_3750`) gives you a stable walk at iteration 0!
   - **Critical gotcha:** Without `MICRODUCK_WARM_START=1`, `mjlab` restores `common_step_counter` from the old checkpoint and jumps your new terrain/smoothness curricula straight to their final stage at iteration 1. Always prefix `MICRODUCK_WARM_START=1` when fine-tuning a new skill from an existing checkpoint!

---

## 3. What Our Custom Task Changes (`thin_books_terrain.py` & `microduck_thin_books_env_cfg.py`)

| Component | Default Flat Walk | Our Thin-Books Task (`Mjlab-ThinBooks-MicroDuck`) |
| :--- | :--- | :--- |
| **Terrain** | Flat plane | **20% flat** + **55% scattered thin books** (4 mm → 24 mm curriculum) + **25% double-stacked books** (5 mm → 22 mm), clear 0.55 m spawn pad |
| **Foot Clearance & Swing Height** | `0.020 m` (2.0 cm) | **`0.032 m` (3.2 cm)** measured by per-foot `TerrainHeightSensorCfg` raycasts |
| **Air-Time Window** | `[0.125, 0.300] s` | **`[0.135, 0.340] s`** (rewards deliberate high strides) |
| **Upright Weight** | `2.0` | **`2.4`** (resists forward face-plant when toe catches a book spine) |
| **Velocity Envelope** | `vx ∈ [-0.4, 0.4]` | **`vx ∈ [-0.25, 0.32]`**, `vy ∈ [-0.20, 0.20]` (controlled stepping) |
| **Smoothness Ramp** | `-0.1 → -1.0` | Starts at **`-0.4`** (so warm-started legs can raise knees higher) → **`-1.0`** by iter 600 |
| **Contact Stability** | `nconmax=35, iter=10` | **`nconmax=200, iter=30, ls_iter=50`** + `_soften_terrain_contacts` |

---

## 4. Step-by-Step Training Workflow (Linux NVIDIA Blackwell Laptop)

`mjlab` runs massively parallel MuJoCo Warp physics directly on your NVIDIA GPU. `official/microduck_rl/pyproject.toml` pins Python `3.12`, `torch==2.9.1`, `warp-lang==1.12.0`, and `mjlab==1.3.0`, which natively support NVIDIA Blackwell (`sm_120`, RTX 50-series laptops on x86_64 Linux as well as GB10/aarch64 via the `pytorch-cu129` index already configured in `pyproject.toml`).

### Step 1: Linux GPU & Auth Prerequisites
1. Verify your NVIDIA driver is recent enough for Blackwell CUDA 12.8+ (**driver ≥ 570 / 575**):
   ```bash
   nvidia-smi
   ```
2. Install [`uv`](https://docs.astral.sh/uv/) if not already installed:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
3. Authenticate with Hugging Face (needed to download Pollen's warm-start checkpoint from `pollen-robotics/microduck-training`) and optionally Weights & Biases:
   ```bash
   uvx --from huggingface_hub hf auth login
   uvx wandb login   # optional, great for watching reward & terrain-level curves
   ```

### Step 2: Clone, Install the Thin Books Task, and Sync Env
```bash
git clone https://github.com/pollen-robotics/microduck_rl
git clone https://github.com/PaulTR/microduck-thin-books-rl

python3 microduck-thin-books-rl/install_into_microduck_rl.py --rl-root ./microduck_rl
cd microduck_rl
uv sync

# Confirm PyTorch CUDA + Warp both see your Blackwell GPU cleanly
uv run python -c "import torch, warp; print(torch.cuda.get_device_name(0), 'CUDA', torch.version.cuda, 'warp', warp.__version__)"
uv run list-envs | grep ThinBooks
```
*(First `uv run` on a fresh Blackwell GPU will JIT-compile Warp PTX/SASS kernels for `sm_120` once and cache them in `~/.cache/warp` — expect ~30–60 s on the very first launch, instant thereafter.)*

### Step 3: Always Run a 5-Iteration Smoke Test First!
Per `AGENTS.md`, a 64-env, 5-iteration smoke test runs in seconds and catches ~95% of config/terrain/NaN bugs immediately:

```bash
MICRODUCK_WARM_START=1 uv run train Mjlab-ThinBooks-MicroDuck \
  --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velocity2/441tzs6d_3750 \
  --env.scene.num-envs 64 \
  --agent.max_iterations 5
```

Verify in the console output:
- Builds cleanly and steps NaN-free
- Actor obs is `65`, actions `15`
- Every `Episode_Reward/*` penalty term is `<= 0` (never positive!)
- Terrain `scattered_books` and `stacked_books` print `[rough terrain] spec_fn: softened ... terrain geoms`

### Step 4: Launch Local Warm-Started Training on Your Blackwell GPU

Because rough/book terrain raises `nconmax=200` (vs `35` for flat ground), size `--env.scene.num-envs` to fit your laptop GPU's VRAM comfortably:

| Laptop GPU VRAM | Recommended `--env.scene.num-envs` | Typical 2,000-iter runtime |
| :--- | :---: | :--- |
| **8 GB** (e.g., RTX 5060 / 5070 Laptop) | `1024` (try `2048` if VRAM permits) | ~20–35 min |
| **12–16 GB** (e.g., RTX 5070 Ti / 5080 Laptop) | `2048` – `4096` | ~15–25 min |
| **24 GB** (e.g., RTX 5090 Laptop) | `4096` | ~10–18 min |

```bash
MICRODUCK_WARM_START=1 uv run train Mjlab-ThinBooks-MicroDuck \
  --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velocity2/441tzs6d_3750 \
  --env.scene.num-envs 2048 \
  --agent.max_iterations 2000
```
*(Checkpoints save every 125 iterations to `logs/rsl_rl/thin_books/<timestamp>_thin_books/model_*.pt`.)*

**What to watch in terminal / W&B (`mjlab_microduck` project):**
- `Curriculum/terrain_levels`: should climb steadily from row `0` (~4 mm) toward rows `6–9` (~18–24 mm). If it stalls at row 2, raise `foot_clearance` weight slightly or reduce `max_thickness` to `0.018 m` first.
- `Episode_Reward/track_linear_velocity`: should recover quickly (within ~150 iters) and stay high while `foot_clearance` improves.
- `Episode_Termination/fell` / `nan_state`: `nan_state` should stay near `0`; if `fell` spikes sharply at iter 600, stretch the `action_rate_weight` ramp out to iter 1000.

*(Once `Mjlab-ThinBooks-MicroDuck` walks well over books, you can also train the real-gear-play twin `Mjlab-ThinBooks-Backlash-MicroDuck` for extra sim2real crispness! And if you ever want to launch a run from macOS without your Linux laptop, just append `--hf-jobs --flavor l4x1` to the exact same command.)*

---

## 5. Watch in Sim, Export ONNX & Rehearse Before Touching Hardware

### Step 5a: Watch Your Policy in the Live MuJoCo Viewer (Linux)
```bash
uv run play Mjlab-ThinBooks-MicroDuck \
  --checkpoint-file logs/rsl_rl/thin_books/<run_dir>/model_1500.pt
```

### Step 5b: Export ONNX (Bakes In the Observation Normalizer!)
```bash
cd /path/to/microduck_rl
uv run scripts/export.py Mjlab-ThinBooks-MicroDuck \
  --checkpoint-file logs/rsl_rl/thin_books/<run_dir>/model_1500.pt \
  --onnx-file thin_books_walk.onnx
```
*(If using W&B runs instead of local checkpoints, swap `--checkpoint-file ...` for `--wandb-run-path <entity>/mjlab_microduck/<run_id> --checkpoint 1500`.)*

### Step 6: Rehearse Your Exported ONNX Locally (BAM Actuators + Delay)
`infer_policy.py` runs the **real BAM XL330 actuator model + 3–6 step command delay** on CPU so you can steer with your keyboard before ever putting the file on your robot:
```bash
# On your Linux laptop:
uv run scripts/infer_policy.py --walking thin_books_walk.onnx

# On macOS (interactive viewer requires mjpython):
uv run mjpython scripts/infer_policy.py --walking thin_books_walk.onnx
```
Verify:
- Stands calmly at zero command (`0.0 m/s`) without jittering
- Lifts feet cleanly (~3 cm) when walking forward, backward, and turning
- Doesn't drift sideways or pitch forward on start/stop

---

## 6. Deploying to Your Physical Microduck

### Option A: Quick Local Test (Over Wi-Fi SSH, Reversible in One Command!)
1. Hold the face **RESET** pinhole for 5 seconds until the duck honks (opens Wi-Fi SSH for 30 min).
2. Copy the ONNX file and hot-load it into the `walk` slot:
   ```bash
   duckctl scp thin_books_walk.onnx :/home/microduck/thin_books_walk.onnx
   duckctl ssh -- sudo robotctl policy load walk /home/microduck/thin_books_walk.onnx
   ```
3. **First test safety checklist:**
   - Hold the duck lightly or place it on a padded mat/carpet first.
   - Press **Start** on the gamepad (or `Enable` in `MicroduckControl.app`) and confirm calm standing at zero command before walking!
   - Place a single thin paperback (~10 mm) in front of it, then step up to thicker books (~15–20 mm).
4. **Instant revert to factory walking policy anytime:**
   ```bash
   duckctl ssh -- sudo robotctl policy reset walk
   ```

### Option B: Publish to Hugging Face Hub (Loadable via `robotctl` & Policy Playground!)
```bash
uv run publish \
  --task Mjlab-ThinBooks-MicroDuck \
  --wandb-run-path <your-wandb-entity>/mjlab_microduck/<run_id> \
  --checkpoint 1500 \
  --repo <your-hf-username>/microduck-thin-books \
  --kind perpetual
```
Then enable `policy.allow_community = true` once in `sudo robotctl configure` and load it on any Microduck with:
```bash
sudo robotctl policy load walk <your-hf-username>/microduck-thin-books
```

---

## 7. Quick Iteration Ideas Once Thin Books Work
- **Multi-surface robustness:** Lower `foot_friction` min from `0.7` to `0.45` in `microduck_thin_books_env_cfg.py` so glossy laminated hardcover book jackets don't cause slips!
- **Add fall recovery:** Warm-start from `hf://pollen-robotics/microduck-training/bundles/velstand/j3tf601c_2999` instead of `velocity2` and build on `make_microduck_velstand_env_cfg(rough=True)` so if Microduck trips on a thick hardcover, it lands gently and stands right back up on its own.
- **Pair with Gemini Live:** Once deployed, your `microduck-gemini-live` brain can spot a book on the floor through the camera, walk straight over it using this gait, and trigger `excited` when it crosses to the other side!
