#!/usr/bin/env python3
"""Idempotently installs the Thin Books custom RL task into `../official/microduck_rl`.

After running this script:
  cd ../official/microduck_rl
  uv run list-envs | grep ThinBooks
  MICRODUCK_WARM_START=1 uv run train Mjlab-ThinBooks-MicroDuck \
      --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velocity2/441tzs6d_3750 \
      --env.scene.num-envs 64 --agent.max_iterations 5 --hf-jobs
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = "# --- thin-books-rl registration ---"


def _default_rl_root() -> Path:
    for cand in (HERE.parent / "official" / "microduck_rl", HERE.parent / "microduck_rl"):
        if cand.exists():
            return cand
    return HERE.parent / "official" / "microduck_rl"

REGISTRATION_SNIPPET = f"""
{MARKER}
from .microduck_thin_books_env_cfg import (
    make_microduck_thin_books_env_cfg,
    MicroduckThinBooksRlCfg,
)

register_mjlab_task(
    task_id="Mjlab-ThinBooks-MicroDuck",
    env_cfg=make_microduck_thin_books_env_cfg(warm_start=True),
    play_env_cfg=make_microduck_thin_books_env_cfg(play=True, warm_start=True),
    rl_cfg=MicroduckThinBooksRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-ThinBooks-Scratch-MicroDuck",
    env_cfg=make_microduck_thin_books_env_cfg(warm_start=False),
    play_env_cfg=make_microduck_thin_books_env_cfg(play=True, warm_start=False),
    rl_cfg=MicroduckThinBooksRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-ThinBooks-Backlash-MicroDuck",
    env_cfg=make_backlash_variant(make_microduck_thin_books_env_cfg(warm_start=True), _BL_WALK),
    play_env_cfg=make_backlash_variant(make_microduck_thin_books_env_cfg(play=True, warm_start=True), _BL_WALK),
    rl_cfg=MicroduckThinBooksRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Install thin-books-rl task into a local microduck_rl clone.")
    parser.add_argument(
        "--rl-root",
        type=Path,
        default=_default_rl_root(),
        help="Path to your local pollen-robotics/microduck_rl checkout",
    )
    args = parser.parse_args()
    tasks_dir = args.rl_root / "src" / "mjlab_microduck" / "tasks"
    init_file = tasks_dir / "__init__.py"

    if not tasks_dir.exists():
        raise SystemExit(
            f"Could not find microduck_rl tasks directory at {tasks_dir}.\n"
            "Clone https://github.com/pollen-robotics/microduck_rl and pass --rl-root /path/to/microduck_rl."
        )

    for filename in ("thin_books_terrain.py", "microduck_thin_books_env_cfg.py"):
        dst = tasks_dir / filename
        shutil.copy2(HERE / filename, dst)
        print(f"Copied {filename} -> {dst}")

    init_text = init_file.read_text()
    if MARKER not in init_text:
        init_file.write_text(init_text.rstrip() + "\n" + REGISTRATION_SNIPPET)
        print(f"Registered Mjlab-ThinBooks-* tasks in {init_file}")
    else:
        print(f"Already registered in {init_file} (skipped duplicate append)")

    print(f"\n✅ Ready! Run from {args.rl_root}:")
    print("   uv run list-envs | grep ThinBooks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
