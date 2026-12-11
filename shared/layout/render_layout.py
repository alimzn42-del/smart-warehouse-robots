"""Draws shared/layout_spec.yaml to shared/layout/layout.png.

Run: python3 shared/layout/render_layout.py

draw_layout() draws the static layout on a given matplotlib axis; the grid env
renderer (M9, ai/envs/render_v2.py) reuses it (D21).
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

try:                                    # imported as a package (grid env renderer)
    from shared.layout.loader import load_layout
except ModuleNotFoundError:             # run as a script from this folder
    from loader import load_layout

COLORS = {
    "wall": "#404040",
    "free": "#f2f2f2",
    "shelf_slot": "#c8a165",
    "pickup": "#2e7d32",
    "delivery_door": "#1565c0",
    "parking": "#9e9e9e",
    "charger": "#f9a825",
    "keepout": "#c62828",
}
OUTPUT = Path(__file__).resolve().parent / "layout.png"


def legend_handles():
    """One legend entry per cell type."""
    return [Patch(color=COLORS[n], label=n) for n in COLORS]


def draw_layout(ax, layout):
    """Draw the static layout (cell types + cell grid) on `ax`. Cell (x, y) is centred at (x, y)."""
    names = list(COLORS)
    index = {name: i for i, name in enumerate(names)}
    image = [[index[layout.type_at(x, y)] for x in range(layout.width)]
             for y in range(layout.height)]
    ax.imshow(image, cmap=ListedColormap([COLORS[n] for n in names]),
              vmin=0, vmax=len(names) - 1, origin="lower")
    ax.set_xticks(range(layout.width))
    ax.set_yticks(range(layout.height))
    ax.set_xticks([v - 0.5 for v in range(layout.width + 1)], minor=True)
    ax.set_yticks([v - 0.5 for v in range(layout.height + 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", length=0)


def render(layout, output=OUTPUT):
    fig, ax = plt.subplots(figsize=(layout.width * 0.6, layout.height * 0.6))
    draw_layout(ax, layout)
    ax.set_xlabel("x (cells)")
    ax.set_ylabel("y (cells)")
    ax.set_title("layout_spec.yaml")
    ax.legend(handles=legend_handles(), loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(output, dpi=120)
    plt.close(fig)
    return output


if __name__ == "__main__":
    plt.switch_backend("Agg")           # file only, no window
    print(render(load_layout()))
