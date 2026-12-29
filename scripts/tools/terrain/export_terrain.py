# SPDX-License-Identifier: Apache-2.0
"""Export a 4×4 LW rough terrain on CPU as a 16-bit PNG and a MuJoCo height field."""

import argparse
import math
import os
from pathlib import Path

PNG_NAME = "blind_rough_and_stairs_terrain.png"
INFO_NAME = "blind_rough_and_stairs_terrain_info.txt"


def generate_mesh(seed):
    """Generate a private copy of the LW preset without changing training RNG state."""
    import numpy as np
    import torch
    from isaaclab.terrains import TerrainGenerator
    from isaaclab.utils import replace
    from robot_lab.tasks.manager_based.locomotion.velocity.mdp.terrains.terrains_cfg import (
        BLIND_ROUGH_AND_STAIRS_TERRAINS_CFG,
    )

    # Isaac Lab's random grid picks CUDA independently of TerrainGenerator.device.
    if torch.cuda.is_available():
        raise RuntimeError("Run the terrain exporter in a CPU process with CUDA_VISIBLE_DEVICES=''")
    cfg = replace(
        BLIND_ROUGH_AND_STAIRS_TERRAINS_CFG,
        seed=seed,
        num_rows=4,
        num_cols=4,
        border_width=0.0,
        curriculum=False,
        difficulty_range=(1.0, 1.0),
        use_cache=False,
    )
    # The layout uses cfg.seed, rough heights use NumPy and grid boxes use PyTorch.
    state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            return TerrainGenerator(cfg=cfg, device="cpu").terrain_mesh
    finally:
        np.random.set_state(state)


def sample_heights(mesh, resolution):
    """Cast vertical rays in batches. Rows run from minimum Y to maximum Y."""
    import numpy as np
    from PIL import Image

    low, high = mesh.bounds
    # MuJoCo maps the first and last samples to the edges of its height field.
    intervals = [float(span) / resolution for span in (high - low)[:2]]
    if not all(math.isfinite(count) and count > 0 for count in intervals):
        raise ValueError("Invalid terrain dimensions or grid spacing")
    nx, ny = (math.ceil(count) + 1 for count in intervals)
    if Image.MAX_IMAGE_PIXELS and nx * ny > Image.MAX_IMAGE_PIXELS:
        raise ValueError(f"Grid {nx}×{ny} exceeds Pillow's image limit. Increase --resolution.")
    x = np.linspace(low[0], high[0], nx)
    y = np.linspace(low[1], high[1], ny)
    heights = np.full(nx * ny, np.nan)
    batch_size = 50_000
    for start in range(0, heights.size, batch_size):
        stop = min(start + batch_size, heights.size)
        rows, cols = np.divmod(np.arange(start, stop), nx)
        origins = np.column_stack((x[cols], y[rows], np.full(stop - start, high[2] + 1.0)))
        directions = np.zeros_like(origins)
        directions[:, 2] = -1.0
        hits, indices, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=False)
        if len(indices) != stop - start:
            raise ValueError(f"Missing {stop - start - len(indices)} terrain samples in batch starting at {start}")
        heights[start + indices] = hits[:, 2]
    if not np.isfinite(heights).all():
        raise ValueError("Nonfinite terrain height")
    return heights.reshape(ny, nx)


def write_heightfield(output_dir, heights, bounds, seed):
    """Publish a new PNG and a directly loadable MJCF document beside it."""
    import numpy as np
    from PIL import Image

    low, high = bounds
    half_x, half_y = (high - low)[:2] / 2
    center_x, center_y = (high + low)[:2] / 2
    z_min = float(heights.min())
    # MuJoCo needs a positive vertical scale even for an all-zero flat image.
    elevation = float(heights.max()) - z_min
    if elevation == 0.0:
        elevation = 1.0
    pixels = np.rint((heights - z_min) / elevation * 65535).astype(np.uint16)
    # PNG rows start at the top. MuJoCo flips them back when loading.
    image = Image.fromarray(np.flipud(pixels))
    xml = f"""<mujoco model="lw_terrain">
  <!-- LW 4x4, seed={seed}, heights in meters -->
  <asset>
    <hfield name="terrain_hfield" file="{PNG_NAME}" size="{half_x:.12g} {half_y:.12g} {elevation:.12g} 0.1"/>
  </asset>
  <worldbody>
    <geom type="hfield" hfield="terrain_hfield" pos="{center_x:.12g} {center_y:.12g} {z_min:.12g}"/>
  </worldbody>
</mujoco>
"""
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / PNG_NAME).open("xb") as stream:
        image.save(stream, format="PNG")
    with (output_dir / INFO_NAME).open("x", encoding="utf-8") as stream:
        stream.write(xml)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output_dir", type=Path, required=True, help="New directory for the PNG and MJCF text")
    parser.add_argument("--resolution", type=float, default=0.02, help="Maximum grid spacing in meters (default 0.02)")
    parser.add_argument("--seed", type=int, default=42, help="Terrain seed (default 42)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.resolution) or args.resolution <= 0:
        parser.error("--resolution must be finite and positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    output = args.output_dir.expanduser().absolute()
    if output != output.resolve() or output.exists():
        parser.error("--output_dir must be a new directory without symlinks or parent traversal")

    print(f"[LW] Generating terrain on CPU with seed {args.seed}", flush=True)
    mesh = generate_mesh(args.seed)
    heights = sample_heights(mesh, args.resolution)
    write_heightfield(output, heights, mesh.bounds, args.seed)
    print(f"[LW] {heights.shape[1]}×{heights.shape[0]} samples, Z range [{heights.min():.6g}, {heights.max():.6g}] m")
    print(f"[LW] Wrote {output / PNG_NAME} and {output / INFO_NAME}")


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    main()
