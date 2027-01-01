#!/usr/bin/env python3
"""Render or interactively view Microduck standing on `ThinBooksTerrainCfg` in MuJoCo.

Works directly on macOS or Linux with zero GPU / mjlab installation required:

  # Save a 2x2 MuJoCo preview sheet (4mm, 14mm, 24mm+stacked, + foot-height scale close-up):
  uvx --with mujoco --with numpy --with pillow python3 preview_terrain.py --out thin_books_preview.png

  # Launch the interactive 3D MuJoCo viewer on macOS (use `python3` on Linux):
  uvx --with mujoco --with numpy mjpython preview_terrain.py --interactive --difficulty 0.7 --double-stack
"""
from __future__ import annotations

import argparse
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent


def _ensure_mjlab_terrain_shim() -> None:
    """Provides lightweight dataclasses matching `mjlab.terrains.terrain_generator` when mjlab isn't installed."""
    if "mjlab.terrains.terrain_generator" in sys.modules:
        return
    try:
        import mjlab.terrains.terrain_generator  # noqa: F401
        return
    except ImportError:
        pass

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


def find_scene_xml(explicit: Path | None = None) -> Path:
    if explicit and explicit.exists():
        return explicit
    for cand in (
        HERE.parent / "official" / "microduck_rl" / "src" / "mjlab_microduck" / "robot" / "microduck" / "scene.xml",
        HERE.parent / "microduck_rl" / "src" / "mjlab_microduck" / "robot" / "microduck" / "scene.xml",
    ):
        if cand.exists():
            return cand
    raise SystemExit(
        "Could not find Microduck's scene.xml. Pass --scene /path/to/microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml"
    )


def build_preview_model(
    scene_xml: Path,
    *,
    difficulty: float = 0.6,
    allow_double_stack: bool = False,
    seed: int = 42,
    tile_size: float = 4.0,
    spawn_clearance: float = 0.42,
    num_books: tuple[int, int] = (14, 18),
    add_scale_lineup: bool = False,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    _ensure_mjlab_terrain_shim()
    sys.path.insert(0, str(HERE))
    from thin_books_terrain import BOOK_PALETTE, ThinBooksTerrainCfg

    spec = mujoco.MjSpec.from_file(str(scene_xml))
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1200

    # Add a `terrain` body offset by (-cx, -cy, 0) so the tile's spawn center lands at (0, 0)
    cx = cy = tile_size / 2.0
    terrain_body = spec.worldbody.add_body(name="terrain", pos=(-cx, -cy, 0.0))

    if add_scale_lineup:
        # Place three reference books right next to Microduck's feet (4mm, 14mm, 24mm) for exact visual scale
        lineup = [
            ("4mm magazine", 0.16, 0.00, 0.004, BOOK_PALETTE[3]),
            ("14mm paperback", 0.16, 0.21, 0.014, BOOK_PALETTE[0]),
            ("24mm hardcover", 0.16, -0.21, 0.024, BOOK_PALETTE[1]),
            ("stacked 24+10mm", 0.38, 0.08, 0.024, BOOK_PALETTE[2]),
        ]
        for _lbl, dx, dy, h, col in lineup:
            g = terrain_body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(0.11, 0.08, h / 2.0),
                pos=(cx + dx, cy + dy, h / 2.0),
                rgba=col,
            )
            g.solref = [0.04, 1.0]
        # Top book on the stacked pair
        top = terrain_body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.085, 0.06, 0.005),
            pos=(cx + 0.38, cy + 0.08, 0.024 + 0.005),
            quat=(0.985, 0.0, 0.0, 0.174),
            rgba=BOOK_PALETTE[4],
        )
        top.solref = [0.04, 1.0]
    else:
        cfg = ThinBooksTerrainCfg(
            size=(tile_size, tile_size),
            num_books_range=num_books,
            spawn_clearance_radius=spawn_clearance,
            allow_double_stack=allow_double_stack,
        )
        out = cfg.function(difficulty, spec, np.random.default_rng(seed))
        # Apply each book's palette color and remove the redundant flat slab so scene.xml's grid shines through
        if out.geometries:
            out.geometries[0].geom.rgba = (0, 0, 0, 0)
            out.geometries[0].geom.contype = 0
            out.geometries[0].geom.conaffinity = 0
        for tg in out.geometries[1:]:
            tg.geom.rgba = tg.color
            tg.geom.solref = [0.04, 1.0]

    model = spec.compile()
    data = mujoco.MjData(model)
    stand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    if stand_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, stand_id)
    mujoco.mj_forward(model, data)
    return model, data


def render_view(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    width: int = 800,
    height: int = 600,
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.08),
    distance: float = 1.65,
    azimuth: float = 135.0,
    elevation: float = -30.0,
) -> np.ndarray:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        return renderer.render().copy()


def render_contact_sheet(scene_xml: Path, out_path: Path, closeup_path: Path | None = None) -> None:
    from PIL import Image, ImageDraw

    panels = [
        ("Row 0 - Easy: 4 mm magazines (difficulty=0.0)", 0.0, False, 11, False, (0.0, 0.0, 0.06), 1.95, 132.0, -34.0),
        ("Row 5 - Medium: ~14 mm paperbacks (difficulty=0.5)", 0.5, False, 22, False, (0.0, 0.0, 0.06), 1.95, 132.0, -34.0),
        ("Row 9 - Hard: 24 mm hardcovers + double stacks (difficulty=1.0)", 1.0, True, 33, False, (0.0, 0.0, 0.06), 1.95, 132.0, -34.0),
        ("Foot-Level Scale: 4 mm (yellow) | 14 mm (blue) | 24 mm (red)", 1.0, False, 44, True, (0.10, 0.0, 0.09), 0.68, 128.0, -16.0),
    ]

    pw, ph = 800, 560
    sheet = Image.new("RGB", (pw * 2, ph * 2), (16, 20, 26))

    for idx, (label, diff, stacked, seed, is_lineup, lookat, dist, az, el) in enumerate(panels):
        model, data = build_preview_model(
            scene_xml,
            difficulty=diff,
            allow_double_stack=stacked,
            seed=seed,
            add_scale_lineup=is_lineup,
        )
        rgb = render_view(model, data, width=pw, height=ph, lookat=lookat, distance=dist, azimuth=az, elevation=el)
        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img)
        draw.rectangle([(0, 0), (pw, 34)], fill=(12, 16, 22))
        draw.text((14, 10), label, fill=(240, 246, 252))

        if is_lineup and closeup_path is not None:
            # Also save a crisp high-res standalone close-up shot
            hi = render_view(
                model,
                data,
                width=1280,
                height=860,
                lookat=(0.11, 0.0, 0.085),
                distance=0.62,
                azimuth=124.0,
                elevation=-14.0,
            )
            hi_img = Image.fromarray(hi)
            hd = ImageDraw.Draw(hi_img)
            hd.rectangle([(0, 0), (1280, 40)], fill=(12, 16, 22))
            hd.text(
                (16, 12),
                "Microduck (25 cm) vs Thin Books Scale:  4 mm (ochre) | 14 mm (blue) | 24 mm (red) | 24+10 mm stacked (green/plum)  - Target foot clearance: 32 mm",
                fill=(240, 246, 252),
            )
            closeup_path.parent.mkdir(parents=True, exist_ok=True)
            hi_img.save(closeup_path)

        r, c = divmod(idx, 2)
        sheet.paste(img, (c * pw, r * ph))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    print(f"✅ Saved MuJoCo preview sheet to {out_path}")
    if closeup_path:
        print(f"✅ Saved close-up scale render to {closeup_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview Microduck on ThinBooksTerrainCfg in MuJoCo.")
    parser.add_argument("--scene", type=Path, default=None, help="Path to Microduck scene.xml")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive 3D MuJoCo viewer")
    parser.add_argument("--difficulty", type=float, default=0.7, help="Curriculum difficulty 0.0..1.0 (interactive mode)")
    parser.add_argument("--double-stack", action="store_true", help="Enable double-stacked books (interactive mode)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=Path, default=Path("thin_books_preview.png"), help="Output 2x2 sheet PNG path")
    parser.add_argument("--closeup-out", type=Path, default=None, help="Optional standalone close-up PNG path")
    args = parser.parse_args()

    scene_xml = find_scene_xml(args.scene)
    if args.interactive:
        import mujoco.viewer

        model, data = build_preview_model(
            scene_xml,
            difficulty=args.difficulty,
            allow_double_stack=args.double_stack,
            seed=args.seed,
        )
        print(f"Launching interactive MuJoCo viewer (difficulty={args.difficulty}, double_stack={args.double_stack})...")
        mujoco.viewer.launch(model, data)
        return 0

    render_contact_sheet(scene_xml, args.out, args.closeup_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
