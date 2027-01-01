# Microduck Thin Books Terrain — MuJoCo 3D Preview

Rendered directly in MuJoCo using Microduck's official `scene.xml` (`STAND` keyframe) and the exact [`ThinBooksTerrainCfg`](./thin_books_terrain.py) box generator.

## Foot-Level Scale Comparison

Shows why stepping over thin books is a great custom RL challenge for a 25 cm biped:
- **Yellow (4 mm):** thin magazine / pamphlet (curriculum row 0)
- **Blue (14 mm):** typical paperback (curriculum row 5)
- **Red (24 mm):** hardcover book — taller than Microduck's foot sole + ankle bracket (curriculum row 9)
- **Green + Plum (24 + 10 mm):** two-tier overlapping stack (`allow_double_stack=True`)

![Microduck Foot-Level Scale vs Thin Books](./assets/thin_books_closeup.png)

## Curriculum Progression (Rows 0, 5, and 9)

Each tile leaves a guaranteed clear circular spawn pad around Microduck's starting pose so episodes never initialize clipped into a book, while scattered books scale smoothly from 4 mm → 24 mm as `terrain_levels` promotes environments.

![Microduck Thin Books Curriculum Grid](./assets/thin_books_grid.png)

## Regenerate or Orbit Live in 3D

```bash
# macOS (interactive MuJoCo viewer requires mjpython):
uvx --with mujoco --with numpy mjpython preview_terrain.py --interactive --difficulty 0.7 --double-stack

# Linux:
uvx --with mujoco --with numpy python3 preview_terrain.py --interactive --difficulty 0.7 --double-stack

# Re-render the PNGs in ./assets/:
uvx --with mujoco --with numpy --with pillow python3 preview_terrain.py \
  --out assets/thin_books_grid.png --closeup-out assets/thin_books_closeup.png
```
