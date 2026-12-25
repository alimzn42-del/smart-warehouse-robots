"""Generate Nav2 keepout mask PGM/YAML from shared/layout_spec.yaml (task A7)."""

from pathlib import Path
import sys
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.layout.loader import load_layout

FREE_VAL = 254      # white: robots may drive here
KEEPOUT_VAL = 0     # black: lethal keepout zone


def read_pgm_size(path):
    """Return (width, height) of a binary P5 PGM file."""
    with open(path, 'rb') as f:
        magic = f.readline().decode().strip()
        if magic != 'P5':
            raise ValueError(f'expected P5 PGM, got {magic}')
        line = f.readline().decode().strip()
        while line.startswith('#'):
            line = f.readline().decode().strip()
        w, h = map(int, line.split())
        return w, h


def generate_mask(maps_dir):
    """Write keepout_mask.pgm and keepout_mask.yaml aligned with map.pgm/map.yaml."""
    map_yaml_path = maps_dir / 'map.yaml'
    map_pgm_path = maps_dir / 'map.pgm'
    with open(map_yaml_path, encoding='utf-8') as f:
        map_cfg = yaml.safe_load(f)

    width, height = read_pgm_size(map_pgm_path)
    res = float(map_cfg['resolution'])
    origin_x, origin_y = float(map_cfg['origin'][0]), float(map_cfg['origin'][1])

    layout = load_layout()
    keepout_cells = set(layout.cells.get('keepout', []))
    cell_size = float(layout.cell_size_m) if hasattr(layout, 'cell_size_m') else 1.0

    data = bytearray([FREE_VAL] * (width * height))
    marked = 0
    for row in range(height):
        wy = origin_y + (height - 1 - row + 0.5) * res
        cy = int(wy // cell_size)
        for col in range(width):
            wx = origin_x + (col + 0.5) * res
            cx = int(wx // cell_size)
            if (cx, cy) in keepout_cells:
                data[row * width + col] = KEEPOUT_VAL
                marked += 1

    mask_pgm = maps_dir / 'keepout_mask.pgm'
    with open(mask_pgm, 'wb') as f:
        f.write(f'P5\n{width} {height}\n255\n'.encode())
        f.write(data)

    mask_yaml = maps_dir / 'keepout_mask.yaml'
    mask_cfg = {
        'image': 'keepout_mask.pgm',
        'mode': 'trinary',
        'resolution': res,
        'origin': [origin_x, origin_y, 0.0],
        'negate': 0,
        'occupied_thresh': 0.65,
        'free_thresh': 0.196,
    }
    with open(mask_yaml, 'w', encoding='utf-8') as f:
        yaml.safe_dump(mask_cfg, f, sort_keys=False)

    print(f'wrote {mask_pgm.name} ({width}x{height}), {marked} keepout pixels for {sorted(keepout_cells)}')
    print(f'wrote {mask_yaml.name}')


if __name__ == '__main__':
    generate_mask(Path(__file__).resolve().parents[1] / 'maps')
