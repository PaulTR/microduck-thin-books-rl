# Microduck Thin Books RL Skill

Custom **MuJoCo Warp (`mjlab`) + PPO** reinforcement learning task and complete sim-to-real training walkthrough teaching **Pollen Robotics Microduck** to walk cleanly over scattered thin books (4 mm magazines → 24 mm hardcovers).

Designed for **local training on a Linux machine with an NVIDIA GPU (including Blackwell / RTX 50-series)**, with optional cloud fallback via Hugging Face Jobs (`--hf-jobs`).

See **[GUIDE.md](./GUIDE.md)** for the full engineering walkthrough, physics rationale, reward-design notes, Blackwell GPU / VRAM tuning, W&B debugging checklist, and safe hardware deployment steps — **[MUJOCO_AND_MJLAB.md](./MUJOCO_AND_MJLAB.md)** for a deep dive into how `mjlab`, MuJoCo Warp, BAM actuators, and MuJoCo itself work together — and **[THIN_BOOKS_PREVIEW.md](./THIN_BOOKS_PREVIEW.md)** for 3D MuJoCo renders of the terrain.

![Microduck Foot-Level Scale vs Thin Books](./assets/thin_books_closeup.png)

## Files
* **[`THIN_BOOKS_PREVIEW.md`](./THIN_BOOKS_PREVIEW.md)** & **[`assets/`](./assets/)** — 3D MuJoCo preview renders (4 mm → 24 mm curriculum grid + foot-level scale shot).
* **[`MUJOCO_AND_MJLAB.md`](./MUJOCO_AND_MJLAB.md)** — Architecture deep dive: how MuJoCo (`MjSpec`/`MjModel`/`MjData`), MuJoCo Warp, `mjlab`'s managers, BAM actuators, `rsl_rl` PPO, CPU rehearsal (`infer_policy.py`), and SITL (`duck-body`) fit together.
* **[`GUIDE.md`](./GUIDE.md)** — Step-by-step training, ONNX export, rehearsal, and deployment manual for the Thin Books skill.
* **[`thin_books_terrain.py`](./thin_books_terrain.py)** — Custom `SubTerrainCfg` (`ThinBooksTerrainCfg`) generating curriculum-scaled scattered & double-stacked books with a guaranteed 0.55 m clear spawn pad and compact MJWarp geom count.
* **[`microduck_thin_books_env_cfg.py`](./microduck_thin_books_env_cfg.py)** — Builds on `make_microduck_velocity_env_cfg(rough=True)` to preserve Microduck's 65D → 15 `mouth-v1` contract and BAM metal-gear actuators while raising foot clearance to 3.2 cm, softening box edge contacts, and collapsing inherited curricula for warm-starting.
* **[`install_into_microduck_rl.py`](./install_into_microduck_rl.py)** — Idempotently copies the task into your `pollen-robotics/microduck_rl` checkout and registers `Mjlab-ThinBooks-MicroDuck`, `Mjlab-ThinBooks-Scratch-MicroDuck`, and `Mjlab-ThinBooks-Backlash-MicroDuck`.
* **[`preview_terrain.py`](./preview_terrain.py)** — Renders a 2×2 MuJoCo preview sheet or launches the interactive 3D MuJoCo viewer showing Microduck standing on `ThinBooksTerrainCfg` (zero GPU/mjlab required).
* **[`test_thin_books_terrain.py`](./test_thin_books_terrain.py)** — Fast offline CPU unit test verifying spawn clearance, height curriculum progression, and geom budget.

## Quickstart (Linux Laptop with NVIDIA Blackwell GPU)

### 1. Prerequisites
* Linux with an NVIDIA driver supporting Blackwell (`nvidia-smi` showing driver **≥ 570 / 575** and CUDA 12.8+).
* **[`uv`](https://docs.astral.sh/uv/)** (`curl -LsSf https://astral.sh/uv/install.sh | sh`) — `uv sync` automatically provisions Python 3.12, `torch==2.9.1` (CUDA), `warp-lang==1.12.0`, `mjlab==1.3.0`, and BAM.
* Hugging Face login (to pull Pollen's official warm-start checkpoint from `pollen-robotics/microduck-training`):
  ```bash
  uvx --from huggingface_hub hf auth login
  uvx wandb login   # optional, recommended for live reward curves
  ```

### 2. Clone, Install Task, and Verify GPU
```bash
git clone https://github.com/pollen-robotics/microduck_rl
git clone https://github.com/PaulTR/microduck-thin-books-rl

python3 microduck-thin-books-rl/install_into_microduck_rl.py --rl-root ./microduck_rl
cd microduck_rl
uv sync

# Verify PyTorch CUDA + MuJoCo Warp see your Blackwell GPU
uv run python -c "import torch, warp; print(torch.cuda.get_device_name(0), 'CUDA', torch.version.cuda, 'warp', warp.__version__)"
uv run list-envs | grep ThinBooks
```

### 3. Run the 5-Iteration Smoke Test, Then Local Training
```bash
# Always run a 5-iteration smoke test first (~15 seconds locally!)
MICRODUCK_WARM_START=1 uv run train Mjlab-ThinBooks-MicroDuck \
  --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velocity2/441tzs6d_3750 \
  --env.scene.num-envs 64 --agent.max_iterations 5

# Full warm-started local training on your Blackwell GPU:
#   - 8–12 GB laptop VRAM:  --env.scene.num-envs 1024 or 2048
#   - 16–24 GB laptop VRAM: --env.scene.num-envs 4096
MICRODUCK_WARM_START=1 uv run train Mjlab-ThinBooks-MicroDuck \
  --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velocity2/441tzs6d_3750 \
  --env.scene.num-envs 2048 --agent.max_iterations 2000
```
*(Optional: no local GPU handy? Add `--hf-jobs --flavor l4x1` to the same command to train remotely on Hugging Face Jobs.)*

### 4. Inspect, Export ONNX, Rehearse, and Deploy
```bash
# Watch your trained policy walk over books in the MuJoCo viewer
uv run play Mjlab-ThinBooks-MicroDuck --checkpoint-file logs/rsl_rl/thin_books/<run_dir>/model_1500.pt

# Export ONNX (bakes in observation normalizer — never convert by hand!)
uv run scripts/export.py Mjlab-ThinBooks-MicroDuck \
  --checkpoint-file logs/rsl_rl/thin_books/<run_dir>/model_1500.pt \
  --onnx-file thin_books_walk.onnx

# Rehearse in CPU MuJoCo with real BAM XL330 actuator physics + delay
# (Linux: `uv run`; macOS: `uv run mjpython`)
uv run scripts/infer_policy.py --walking thin_books_walk.onnx
```
See **[GUIDE.md](./GUIDE.md)** for full reward tuning, VRAM/Blackwell notes, and `robotctl policy load walk` / `policy reset walk` hardware deployment.

### 5. Run Terrain Unit Test (CPU, <2 s)
```bash
uvx --with pytest --with numpy pytest -v test_thin_books_terrain.py
```
