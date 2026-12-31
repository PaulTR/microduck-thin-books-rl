"""Custom mjlab terrain generator: flat floor scattered with thin books.

Follows the exact `SubTerrainCfg` pattern of `mjlab_microduck/tasks/slope_terrain.py`.
Designed for Microduck (~25 cm tall, ~800 g, 1–3 cm foot lift):
- Difficulty 0.0 -> 4 mm magazines / pamphlets (easy step-over)
- Difficulty 1.0 -> 24 mm hardcover books (challenging high-clearance stepping)
- Guaranteed clear spawn pad around the tile center so episodes never start
  clipped inside a book geom.
- Low geom budget per tile (<= 18 books/tile) so 10x20 terrain grids stay well
  under MJWarp GPU memory limits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)

BOOK_PALETTE = (
    (0.22, 0.38, 0.62, 1.0),  # navy hardcover
    (0.68, 0.24, 0.22, 1.0),  # crimson novel
    (0.24, 0.52, 0.36, 1.0),  # forest textbook
    (0.76, 0.58, 0.22, 1.0),  # ochre paperback
    (0.46, 0.34, 0.58, 1.0),  # plum monograph
    (0.32, 0.36, 0.42, 1.0),  # slate handbook
)


def book_thickness_for_difficulty(
    difficulty: float, min_h: float = 0.004, max_h: float = 0.024
) -> float:
    """Linearly interpolates book thickness (metres) with curriculum difficulty [0, 1]."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    return min_h + d * (max_h - min_h)


@dataclass(kw_only=True)
class ThinBooksTerrainCfg(SubTerrainCfg):
    """Flat floor tile scattered with rectangular book obstacles of curriculum-scaled height."""

    min_thickness: float = 0.004           # 4 mm thin magazine at difficulty=0
    max_thickness: float = 0.024           # 24 mm hardcover book at difficulty=1
    thickness_jitter: float = 0.25         # ±25% per-book height variation around target
    width_range: tuple[float, float] = (0.14, 0.22)   # 14–22 cm book width
    length_range: tuple[float, float] = (0.20, 0.28)  # 20–28 cm book length
    num_books_range: tuple[int, int] = (10, 18)       # keeps total box count compact for MJWarp
    spawn_clearance_radius: float = 0.55   # clear flat circle around tile center for spawn
    allow_double_stack: bool = False       # optional second smaller book stacked on top
    floor_thickness: float = 0.20          # solid floor slab thickness below z=0

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        sx, sy = float(self.size[0]), float(self.size[1])
        cx, cy = sx / 2.0, sy / 2.0

        # 1. Base flat floor slab with top surface at z = 0.0
        floor = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(sx / 2.0, sy / 2.0, self.floor_thickness / 2.0),
            pos=(cx, cy, -self.floor_thickness / 2.0),
        )
        geometries: list[TerrainGeometry] = [
            TerrainGeometry(geom=floor, color=(0.50, 0.52, 0.54, 1.0))
        ]

        # 2. Scatter thin books around the tile (outside the spawn clearance pad)
        base_h = book_thickness_for_difficulty(
            difficulty, self.min_thickness, self.max_thickness
        )
        n_books = int(rng.integers(self.num_books_range[0], self.num_books_range[1] + 1))
        margin = 0.35
        placed_centers: list[tuple[float, float, float]] = []

        for idx in range(n_books):
            w = float(rng.uniform(self.width_range[0], self.width_range[1]))
            l = float(rng.uniform(self.length_range[0], self.length_range[1]))
            h_scale = float(rng.uniform(1.0 - self.thickness_jitter, 1.0 + self.thickness_jitter))
            h = float(np.clip(base_h * h_scale, self.min_thickness * 0.75, self.max_thickness * 1.15))
            radius = 0.5 * math.hypot(w, l)

            # Rejection-sample a position clear of spawn and not heavily overlapping other books
            px = py = None
            for _attempt in range(30):
                cand_x = float(rng.uniform(margin, sx - margin))
                cand_y = float(rng.uniform(margin, sy - margin))
                if math.hypot(cand_x - cx, cand_y - cy) < (self.spawn_clearance_radius + radius):
                    continue
                if any(
                    math.hypot(cand_x - ox, cand_y - oy) < 0.75 * (radius + orad)
                    for ox, oy, orad in placed_centers
                ):
                    continue
                px, py = cand_x, cand_y
                break

            if px is None or py is None:
                continue
            placed_centers.append((px, py, radius))

            yaw = float(rng.uniform(0.0, 2.0 * math.pi))
            half_yaw = 0.5 * yaw
            quat = (math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw))
            color = BOOK_PALETTE[idx % len(BOOK_PALETTE)]

            book = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(l / 2.0, w / 2.0, h / 2.0),
                pos=(px, py, h / 2.0),
                quat=quat,
            )
            geometries.append(TerrainGeometry(geom=book, color=color))

            # Optional second thinner paperback offset on top (creates two-tier lip)
            if self.allow_double_stack and difficulty > 0.35 and rng.random() < 0.35:
                top_w = w * 0.72
                top_l = l * 0.72
                top_h = min(0.010, h * 0.55)
                top_yaw = yaw + float(rng.uniform(-0.35, 0.35))
                top_book = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(top_l / 2.0, top_w / 2.0, top_h / 2.0),
                    pos=(px, py, h + top_h / 2.0),
                    quat=(math.cos(0.5 * top_yaw), 0.0, 0.0, math.sin(0.5 * top_yaw)),
                )
                geometries.append(
                    TerrainGeometry(geom=top_book, color=BOOK_PALETTE[(idx + 2) % len(BOOK_PALETTE)])
                )

        return TerrainOutput(
            origin=np.array([cx, cy, 0.0]),
            geometries=geometries,
        )
