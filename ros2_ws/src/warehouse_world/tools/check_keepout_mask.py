"""Verify every pixel of keepout_mask.pgm/yaml against the layout (task A7)."""

from pathlib import Path
import sys
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.layout.loader import load_layout
from generate_keepout_mask import FREE_VAL, KEEPOUT_VAL, PADDING_M, is_keepout_point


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
    """Assert mask metadata and every pixel match layout keepout cells + padding."""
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
    keepout_cells = sorted(layout.cells.get('keepout', []))
    cell_size = float(layout.cell_size)

    mismatches = 0
    blocked = 0
    for row in range(kh):
        wy = oy + (kh - 1 - row + 0.5) * res
        for col in range(kw):
            wx = ox + (col + 0.5) * res
            expected = (
                KEEPOUT_VAL
                if is_keepout_point(wx, wy, keepout_cells, cell_size, PADDING_M)
                else FREE_VAL
            )
            actual = kpix[row * kw + col]
            if expected == KEEPOUT_VAL:
                blocked += 1
            if actual != expected:
                mismatches += 1

    assert mismatches == 0, f'{mismatches} pixels do not match expected keepout mask'
    print(
        f'keepout mask OK: {kw}x{kh}, {blocked} blocked pixels '
        f'(padding={PADDING_M} m), 0/{kw * kh} mismatches'
    )


if __name__ == '__main__':
    check(Path(__file__).resolve().parents[1] / 'maps')
