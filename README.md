# Microduck Thin Books RL Skill

Custom **MuJoCo Warp (`mjlab`) + PPO** reinforcement learning task and complete sim-to-real training walkthrough teaching **Pollen Robotics Microduck** to walk cleanly over scattered thin books (4 mm magazines → 24 mm hardcovers) — trainable directly from macOS via Hugging Face cloud GPUs (`--hf-jobs`).

See **[GUIDE.md](./GUIDE.md)** for the full engineering walkthrough, physics rationale, reward-design notes, W&B debugging checklist, and safe hardware deployment steps.

## Files
* **[`thin_books_terrain.py`](./thin_books_terrain.py)** — Custom `SubTerrainCfg` (`ThinBooksTerrainCfg`) generating curriculum-scaled scattered & double-stacked books with a guaranteed 0.55 m clear spawn pad and compact MJWarp geom count.
* **[`microduck_thin_books_env_cfg.py`](./microduck_thin_books_env_cfg.py)** — Builds on `make_microduck_velocity_env_cfg(rough=True)` to preserve Microduck's 65D → 15 `mouth-v1` contract and BAM metal-gear actuators while raising foot clearance to 3.2 cm, softening box edge contacts, and collapsing inherited curricula for warm-starting.
* **[`install_into_microduck_rl.py`](./install_into_microduck_rl.py)** — Idempotently copies the task into your `pollen-robotics/microduck_rl` checkout and registers `Mjlab-ThinBooks-MicroDuck`, `Mjlab-ThinBooks-Scratch-MicroDuck`, and `Mjlab-ThinBooks-Backlash-MicroDuck`.
* **[`test_thin_books_terrain.py`](./test_thin_books_terrain.py)** — Fast offline CPU unit test verifying spawn clearance, height curriculum progression, and geom budget.

## Quickstart (From macOS)

### 1. Prerequisites
```bash
# Clone the official RL stack if you haven't already
git clone https://github.com/pollen-robotics/microduck_rl

# Authenticate with Hugging Face (for --hf-jobs & warm-start checkpoints) and optional W&B
uvx --from huggingface_hub hf auth login
uvx wandb login
```

### 2. Verify Terrain Tests Locally (CPU, <2 s)
```bash
uvx --with pytest --with numpy pytest -v test_thin_books_terrain.py
```

### 3. Install Task into `microduck_rl`
```bash
python3 install_into_microduck_rl.py --rl-root /path/to/microduck_rl
cd /path/to/microduck_rl
```

### 4. Run the 5-Iteration Smoke Test, Then Full Training on HF Jobs
```bash
# Always run a 5-iteration smoke test first!
MICRODUCK_WARM_START=1 uv run train Mjlab-ThinBooks-MicroDuck \
  --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velocity2/441tzs6d_3750 \
  --env.scene.num-envs 64 --agent.max_iterations 5 --hf-jobs --flavor l4x1

# Full warm-started training (~30–60 min on L4)
MICRODUCK_WARM_START=1 uv run train Mjlab-ThinBooks-MicroDuck \
  --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velocity2/441tzs6d_3750 \
  --env.scene.num-envs 4096 --agent.max_iterations 2000 \
  --hf-jobs --flavor l4x1 --run-name thin-books-v1
```

### 5. Export ONNX, Rehearse on Mac CPU, and Deploy
Read **[GUIDE.md](./GUIDE.md)** sections 5–6 for exact `scripts/export.py`, `uv run mjpython scripts/infer_policy.py`, and `robotctl policy load walk` / `policy reset walk` commands.
