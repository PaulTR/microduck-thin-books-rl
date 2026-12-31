"""Microduck custom RL task: walking cleanly over scattered thin books.

Built directly on `make_microduck_velocity_env_cfg(rough=True)` so it preserves
ALL 2026-12 sim2real invariants automatically:
- 65D actor obs -> 15 actions (`mouth-v1` hot-swappable policy contract)
- BAM metal-gear XL330 actuator model + 3-6 step command delay
- Domain randomization (CoM, head CoM, mass/inertia, BAM friction, armature,
  IMU misalignment, encoder bias, velocity pushes)
- Softened box edge contacts (`_soften_terrain_contacts`, `nconmax=200`, `iterations=30`)

Recommended training mode: warm-start from Pollen's official walking checkpoint
with `MICRODUCK_WARM_START=1` so the robot already walks cleanly at iteration 0
and spends its budget learning higher foot clearance and step-up/step-down balance!
"""
from __future__ import annotations

from copy import deepcopy

import mjlab.terrains as terrain_gen
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    NUM_STEPS_PER_ENV,
    _soften_terrain_contacts,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.thin_books_terrain import ThinBooksTerrainCfg

# High-clearance stepping targets (normal flat walk uses 0.020 m)
TARGET_BOOK_CLEARANCE_M = 0.032  # 3.2 cm peak foot clearance over book spines

MICRODUCK_THIN_BOOKS_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    curriculum=True,
    sub_terrains={
        # Keep 20% flat tiles so flat-ground walking stability never regresses
        "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.20),
        # Main curriculum: single scattered thin books (4 mm -> 24 mm)
        "scattered_books": ThinBooksTerrainCfg(
            proportion=0.55,
            min_thickness=0.004,
            max_thickness=0.024,
            num_books_range=(12, 18),
            spawn_clearance_radius=0.55,
            allow_double_stack=False,
        ),
        # Harder variant: slightly thicker + occasional two-book overlaps
        "stacked_books": ThinBooksTerrainCfg(
            proportion=0.25,
            min_thickness=0.005,
            max_thickness=0.022,
            num_books_range=(10, 15),
            spawn_clearance_radius=0.60,
            allow_double_stack=True,
        ),
    },
    add_lights=False,
)


def _collapse_inherited_walk_curricula(cfg: ManagerBasedRlEnvCfg) -> None:
    """For warm-starting from an already-trained walking checkpoint.

    Mirrors VelStand's warm-start rule in `AGENTS.md`: keep the source walk's
    full head range, standing-env fraction, and CoM DR active from step 0 so
    the policy doesn't drift back to easier conditions, while temporarily
    relaxing `action_rate_l2` so the legs can discover higher knee lift!
    """
    for cname in ("standing_envs", "head_pose_range", "com_range", "head_com_range", "head_pose_bias_weight"):
        term = cfg.curriculum.get(cname)
        if not term:
            continue
        for key in ("weight_stages", "standing_stages", "range_stages"):
            stages = term.params.get(key)
            if isinstance(stages, list) and stages:
                final_stage = dict(stages[-1])
                final_stage["step"] = 0
                term.params[key] = [final_stage]

    # Relax smoothness briefly during obstacle-clearance adaptation, then restore -1.0
    cfg.rewards["action_rate_l2"].weight = -0.4
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.4},
                {"step": 300 * NUM_STEPS_PER_ENV, "weight": -0.7},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": -1.0},
            ],
        },
    )


def make_microduck_thin_books_env_cfg(
    play: bool = False,
    warm_start: bool = True,
) -> ManagerBasedRlEnvCfg:
    """Builds the thin-book obstacle stepping environment for Microduck."""
    cfg = make_microduck_velocity_env_cfg(play=play, rough=True)

    # 1. Swap in the thin-books terrain generator + softened edge contacts
    terrain_cfg = deepcopy(MICRODUCK_THIN_BOOKS_TERRAINS_CFG)
    if play:
        terrain_cfg.curriculum = False
        terrain_cfg.num_rows = 4
        terrain_cfg.num_cols = 4
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = terrain_cfg
    cfg.scene.spec_fn = _soften_terrain_contacts

    # 2. Encourage clean foot lift over 1-2.4 cm book edges (sensor-driven ray clearance)
    cfg.rewards["foot_clearance"].params["target_height"] = TARGET_BOOK_CLEARANCE_M
    cfg.rewards["foot_swing_height"].params["target_height"] = TARGET_BOOK_CLEARANCE_M

    # Slightly wider air-time window so deliberate step-ups aren't clipped
    cfg.rewards["air_time"].params["threshold_min"] = 0.135
    cfg.rewards["air_time"].params["threshold_max"] = 0.340

    # Slightly stronger upright reward to prevent tripping forward off book edges
    cfg.rewards["upright"].weight = 2.4

    # 3. Deliberate, realistic velocity command envelope for book traversal
    cmd = cfg.commands["twist"]
    cmd.ranges.lin_vel_x = (-0.25, 0.32)
    cmd.ranges.lin_vel_y = (-0.20, 0.20)
    cmd.ranges.ang_vel_z = (-1.0, 1.0)

    # 4. Warm-start curriculum pacing
    if warm_start:
        _collapse_inherited_walk_curricula(cfg)

    return cfg


MicroduckThinBooksRlCfg = deepcopy(MicroduckRlCfg)
MicroduckThinBooksRlCfg.experiment_name = "thin_books"
MicroduckThinBooksRlCfg.run_name = "thin_books"
MicroduckThinBooksRlCfg.max_iterations = 2500
MicroduckThinBooksRlCfg.save_interval = 125
