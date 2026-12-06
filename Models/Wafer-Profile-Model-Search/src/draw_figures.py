#!/usr/bin/env python3
"""Draw the distribution shift taxonomy and the output representation figures.

Usage:
    python3 src/draw_figures.py --output-folder wafer-profile-model-search-ko_fig

Each figure is rendered as SVG and PNG, and only the smaller file is kept.
"""
__author__ = 'yRocket'
__version__ = "0.0.1+20261206"  # Semantic Versioning: Major.Minor.Patch+YYYYMMDD
__all__ = ['draw_distribution_shift', 'draw_output_structure', 'save_smaller']

import argparse
import math
import pathlib
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TABLEAU_COLORS  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

REFERENCE_WIDTH: float = 9.0
FONT_SIZES: dict = {'text': 12.0, 'box_title': 16.0, 'pane_caption': 14.0}  # points at REFERENCE_WIDTH
EDGE_COLOR: str = TABLEAU_COLORS['tab:gray']
LINE_COLOR: str = TABLEAU_COLORS['tab:gray']
NODE_COLOR: str = TABLEAU_COLORS['tab:cyan']
OUTPUT_COLOR: str = TABLEAU_COLORS['tab:blue']
ACCENT_COLOR: str = TABLEAU_COLORS['tab:green']
PNG_DPI: int = 300

plt.rcParams.update({'svg.fonttype': 'path', 'font.family': 'DejaVu Sans'})


def _box(ax: plt.Axes, cx: float, cy: float, w: float, h: float, text: str, fontsize: float,
         dashed: bool = False, edge: str = EDGE_COLOR) -> None:
    """Draw a rounded box centered at (cx, cy) with centered text."""
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.15',
                                facecolor='white', edgecolor=edge, linewidth=1.6,
                                linestyle='--' if dashed else '-'))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fontsize, linespacing=1.4)


def _elbow(ax: plt.Axes, parent: tuple, children: list, mid_y: float) -> None:
    """Connect a parent bottom point to child top points with orthogonal lines."""
    px, py = parent
    ax.plot([px, px], [py, mid_y], color=LINE_COLOR, lw=1.6)
    xs = [c[0] for c in children]
    ax.plot([min(xs), max(xs)], [mid_y, mid_y], color=LINE_COLOR, lw=1.6)
    for cx, cy in children:
        ax.plot([cx, cx], [mid_y, cy], color=LINE_COLOR, lw=1.6)


def _arrow(ax: plt.Axes, x0: float, x1: float, y: float) -> None:
    """Draw a horizontal arrow from x0 to x1 at height y."""
    ax.annotate('', xy=(x1, y), xytext=(x0, y),
                arrowprops={'arrowstyle': '->', 'color': 'black', 'lw': 1.6, 'mutation_scale': 22})


def draw_distribution_shift(figsize: tuple = (9.0, 6.4)) -> plt.Figure:
    """Draw the distribution shift taxonomy tree with the temporal behavior axis."""
    scale = figsize[0] / REFERENCE_WIDTH
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.5)
    ax.axis('off')
    big, small = FONT_SIZES['box_title'] * scale, FONT_SIZES['text'] * scale
    _box(ax, cx=6.0, cy=7.6, w=5.0, h=1.1, text='Distribution Shift', fontsize=big)
    _box(ax, cx=3.0, cy=5.3, w=5.2, h=1.3, text='Covariate Shift\nP(x)', fontsize=big)
    _box(ax, cx=9.0, cy=5.3, w=5.2, h=1.3, text='Concept Drift\nP(y | x)', fontsize=big)
    _box(ax, cx=1.5, cy=2.9, w=2.8, h=1.1, text='Within Support\n(Interpolation)', fontsize=small)
    _box(ax, cx=4.5, cy=2.9, w=2.8, h=1.1, text='Outside Support\n(Extrapolation)', fontsize=small)
    _box(ax, cx=6.0, cy=0.8, w=11.6, h=0.9, text='Temporal behavior: Gradual / Abrupt / Recurring',
         fontsize=small * 1.1, dashed=True, edge=ACCENT_COLOR)
    _elbow(ax, parent=(6.0, 7.05), children=[(3.0, 5.95), (9.0, 5.95)], mid_y=6.5)
    _elbow(ax, parent=(3.0, 4.65), children=[(1.5, 3.45), (4.5, 3.45)], mid_y=4.05)
    fig.tight_layout()
    return fig


def draw_output_structure(figsize: tuple = (9.0, 10.0)) -> plt.Figure:
    """Draw (a) shared output representation and (b) output relationship modeling, one panel per row."""
    scale = figsize[0] / REFERENCE_WIDTH
    fig, (ax_a, ax_b) = plt.subplots(nrows=2, figsize=figsize)
    big, small = FONT_SIZES['box_title'] * scale, FONT_SIZES['text'] * scale
    for ax in (ax_a, ax_b):
        ax.set_xlim(0, 12)
        ax.set_ylim(-0.6, 6)
        ax.set_aspect('equal')
        ax.axis('off')

    # (a) input -> shared latent factors -> outputs
    _box(ax_a, cx=1.5, cy=3.0, w=2.2, h=1.6, text='Input\nx', fontsize=big)
    _arrow(ax_a, x0=2.6, x1=4.1, y=3.0)
    ax_a.add_patch(FancyBboxPatch((4.2, 0.8), 3.1, 4.4, boxstyle='round,pad=0,rounding_size=0.25',
                                  facecolor='white', edgecolor=ACCENT_COLOR, linewidth=1.6, linestyle='--'))
    latent = [(5.8, y) for y in (4.0, 3.0, 2.0)]
    outputs = [(9.8, 5.2 - 0.8 * i) for i in range(6)]
    for lx, ly in latent:
        for ox, oy in outputs:
            ax_a.plot([lx, ox], [ly, oy], color=NODE_COLOR, lw=0.8, alpha=0.6)
    for lx, ly in latent:
        ax_a.add_patch(Circle((lx, ly), 0.3, color=NODE_COLOR))
    for ox, oy in outputs:
        ax_a.add_patch(Circle((ox, oy), 0.27, color=OUTPUT_COLOR))
    ax_a.text(5.75, 0.3, 'Shared latent factors', ha='center', va='center', fontsize=small * 1.1)
    ax_a.text(10.8, 3.0, r'$\hat{y}$', ha='center', va='center', fontsize=big * 1.2)

    # (b) input -> model -> output graph over measurement locations
    _box(ax_b, cx=1.5, cy=3.0, w=2.2, h=1.6, text='Input\nx', fontsize=big)
    _arrow(ax_b, x0=2.6, x1=3.9, y=3.0)
    _box(ax_b, cx=5.0, cy=3.0, w=2.2, h=1.6, text='Model', fontsize=big)
    _arrow(ax_b, x0=6.1, x1=7.4, y=3.0)
    center, radius = (9.6, 3.0), 1.7
    ax_b.add_patch(Circle(center, 2.2, facecolor='white', edgecolor=EDGE_COLOR, linewidth=1.6))
    ring = [(center[0] + radius * math.cos(math.pi / 2 + 2 * math.pi * k / 8),
             center[1] + radius * math.sin(math.pi / 2 + 2 * math.pi * k / 8)) for k in range(8)]
    for k, (rx, ry) in enumerate(ring):
        nx, ny = ring[(k + 1) % 8]
        ax_b.plot([rx, nx], [ry, ny], color=NODE_COLOR, lw=1.4)
        ax_b.plot([rx, center[0]], [ry, center[1]], color=NODE_COLOR, lw=1.4)
    for rx, ry in ring + [center]:
        ax_b.add_patch(Circle((rx, ry), 0.25, color=NODE_COLOR))

    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=3.0)
    for ax, label in ((ax_a, '(a) P4 shared output representation'), (ax_b, '(b) P5 output relationship modeling')):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, box.y0 - 0.02, label, ha='center', va='top',
                 fontsize=FONT_SIZES['pane_caption'] * scale)
    return fig


def save_smaller(fig: plt.Figure, stem: pathlib.Path) -> pathlib.Path:
    """Save SVG and PNG, keep the smaller file, delete the other, and return the kept path."""
    svg, png = stem.with_suffix('.svg'), stem.with_suffix('.png')
    fig.savefig(svg, bbox_inches='tight', facecolor='white')
    fig.savefig(png, dpi=PNG_DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    keep, drop = (svg, png) if svg.stat().st_size <= png.stat().st_size else (png, svg)
    drop.unlink()
    if keep.stat().st_size == 0:
        raise RuntimeError(f"empty figure file: {keep}")
    return keep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"{pathlib.Path(__file__).name} {__version__}: draw the distribution shift "
                    "and output structure figures.")
    parser.add_argument('-v', '--version', action='version', version=__version__)
    parser.add_argument('--output-folder', required=True, type=pathlib.Path,
                        help='folder where the figure files are written')
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)
    args = parser.parse_args()
    if not args.output_folder.is_dir():
        parser.print_help()
        sys.exit(f"output folder not found: {args.output_folder}")
    return args


if __name__ == '__main__':
    cli = parse_args()
    for name, figure in (('fig3_distribution_shift', draw_distribution_shift()),
                         ('fig4_output_structure', draw_output_structure())):
        print(save_smaller(fig=figure, stem=cli.output_folder / name))
