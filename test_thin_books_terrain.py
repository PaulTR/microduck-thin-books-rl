"""Fast CPU verification tests for `ThinBooksTerrainCfg` (no GPU or mjlab required)."""
from __future__ import annotations

import math
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _install_mjlab_stubs():
    """Minimal stub for `mjlab.terrains.terrain_generator` + `mujoco` so geometry logic tests run anywhere."""
    if "mujoco" not in sys.modules:
        mj = types.ModuleType("mujoco")

        class _MjtGeom:
            mjGEOM_BOX = 6

        class _FakeGeom:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class _FakeBody:
            def __init__(self):
                self.geoms = []

            def add_geom(self, **kwargs):
                g = _FakeGeom(**kwargs)
                self.geoms.append(g)
                return g

        class _FakeSpec:
            def __init__(self):
                self._terrain = _FakeBody()

            def body(self, name):
                assert name == "terrain"
                return self._terrain

        mj.mjtGeom = _MjtGeom
        mj.MjSpec = _FakeSpec
        sys.modules["mujoco"] = mj

    if "mjlab.terrains.terrain_generator" not in sys.modules:
        pkg = types.ModuleType("mjlab")
        ter = types.ModuleType("mjlab.terrains")
        gen = types.ModuleType("mjlab.terrains.terrain_generator")

        @dataclass(kw_only=True)
        class SubTerrainCfg:
            proportion: float = 1.0
            size: tuple[float, float] = (8.0, 8.0)

        @dataclass
        class TerrainGeometry:
            geom: Any
            color: tuple[float, float, float, float]

        @dataclass
        class TerrainOutput:
            origin: np.ndarray
            geometries: list[TerrainGeometry] = field(default_factory=list)

        gen.SubTerrainCfg = SubTerrainCfg
        gen.TerrainGeometry = TerrainGeometry
        gen.TerrainOutput = TerrainOutput
        sys.modules["mjlab"] = pkg
        sys.modules["mjlab.terrains"] = ter
        sys.modules["mjlab.terrains.terrain_generator"] = gen


def test_thin_books_terrain_generation_and_spawn_clearance():
    _install_mjlab_stubs()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mujoco
    from thin_books_terrain import ThinBooksTerrainCfg, book_thickness_for_difficulty

    assert math.isclose(book_thickness_for_difficulty(0.0), 0.004)
    assert math.isclose(book_thickness_for_difficulty(1.0), 0.024)

    cfg = ThinBooksTerrainCfg(size=(8.0, 8.0), allow_double_stack=True)
    spec_easy = mujoco.MjSpec()
    out_easy = cfg.function(0.0, spec_easy, np.random.default_rng(7))

    spec_hard = mujoco.MjSpec()
    out_hard = cfg.function(1.0, spec_hard, np.random.default_rng(7))

    # Origin must be at tile center on floor z=0
    assert np.allclose(out_easy.origin, [4.0, 4.0, 0.0])
    # First geom is floor slab, followed by books
    assert len(out_easy.geometries) >= 11
    assert len(out_hard.geometries) <= 40  # compact MJWarp box budget

    # Verify spawn clearance pad is strictly clear of all books
    cx, cy = 4.0, 4.0
    easy_heights = []
    for tg in out_easy.geometries[1:]:
        px, py, pz = tg.geom.pos
        hx, hy, hz = tg.geom.size
        dist = math.hypot(px - cx, py - cy)
        assert dist >= cfg.spawn_clearance_radius, f"Book too close to spawn: {dist:.3f}m"
        easy_heights.append(hz * 2.0)

    hard_heights = [tg.geom.size[2] * 2.0 for tg in out_hard.geometries[1:]]
    assert np.mean(hard_heights) > np.mean(easy_heights) * 2.5
