"""Verify keepout_mask.pgm/yaml match map.pgm/yaml and layout keepout cells (task A7)."""

from pathlib import Path
import sys
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.layout.loader import load_layout


def read_pgm(path):
    """Return (width, height, pixels) of a binary P5 PGM file."""
    with open(path, 'rb') as f:
        assert f.readline().decode().strip() == 'P5', 'not a P5 PGM'
        line = f.readline().decode().strip()
        while line.startswith('#'):
            line = f.readline().decode().strip()
        w, h = map(int, line.split())
        maxval = int(f.readline().decode().strip())
        assert maxval == 255, f'unexpected maxval {maxval}'
        pixels = f.read()
        assert len(pixels) == w * h, f'expected {w * h} bytes, got {len(pixels)}'
        return w, h, pixels


def check(maps_dir):
    """Assert mask alignment, dimensions, keepout cells, and free cells."""
    with open(maps_dir / 'map.yaml', encoding='utf-8') as f:
        map_cfg = yaml.safe_load(f)
    with open(maps_dir / 'keepout_mask.yaml', encoding='utf-8') as f:
        mask_cfg = yaml.safe_load(f)

    assert mask_cfg['resolution'] == map_cfg['resolution'], 'resolution mismatch'
    assert mask_cfg['origin'][:2] == map_cfg['origin'][:2], 'origin mismatch'

    mw, mh, _ = read_pgm(maps_dir / 'map.pgm')
    kw, kh, kpix = read_pgm(maps_dir / 'keepout_mask.pgm')
    assert (kw, kh) == (mw, mh), f'size mismatch: {(kw, kh)} != {(mw, mh)}'

    res = float(mask_cfg['resolution'])
    ox, oy = float(mask_cfg['origin'][0]), float(mask_cfg['origin'][1])
    layout = load_layout()

    def pixel_at_world(wx, wy):
        col = int((wx - ox) / res)
        row = kh - 1 - int((wy - oy) / res)
        assert 0 <= col < kw and 0 <= row < kh, f'world point {(wx, wy)} outside mask'
        return kpix[row * kw + col]

    for cell in layout.cells.get('keepout', []):
        wx, wy = layout.cell_center_m(*cell)
        val = pixel_at_world(wx, wy)
        assert val == 0, f'keepout cell {cell} at {(wx, wy)} is {val}, expected 0'

    for cell in ((7, 3), (7, 6), (7, 1)):
        wx, wy = layout.cell_center_m(*cell)
        val = pixel_at_world(wx, wy)
        assert val == 254, f'free cell {cell} at {(wx, wy)} is {val}, expected 254'

    blocked = sum(1 for p in kpix if p == 0)
    print(f'keepout mask OK: {kw}x{kh}, {blocked} blocked pixels, all checks passed')


if __name__ == '__main__':
    check(Path(__file__).resolve().parents[1] / 'maps')
