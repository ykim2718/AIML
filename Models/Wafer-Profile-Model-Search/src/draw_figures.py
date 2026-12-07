#!/usr/bin/env python3
"""Draw the distribution shift matrix and the output representation figures.

Usage:
    python3 src/draw_figures.py --output-folder wafer-profile-model-search-ko_fig

Each figure is rendered as SVG and PNG, and only the smaller file is kept.
"""
__author__ = 'yRocket'
__version__ = "0.1.3+20261207"  # Semantic Versioning: Major.Minor.Patch+YYYYMMDD
__all__ = ['draw_distribution_shift', 'draw_output_structure', 'save_smaller']

import argparse
import math
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TABLEAU_COLORS  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

REFERENCE_WIDTH: float = 9.0
FONT_SIZES: dict = {'text': 12.0, 'axis_label': 14.0, 'box_title': 16.0, 'pane_caption': 14.0}  # points at REFERENCE_WIDTH
EDGE_COLOR: str = TABLEAU_COLORS['tab:gray']
LINE_COLOR: str = TABLEAU_COLORS['tab:gray']
NODE_COLOR: str = TABLEAU_COLORS['tab:cyan']
OUTPUT_COLOR: str = TABLEAU_COLORS['tab:blue']
ACCENT_COLOR: str = TABLEAU_COLORS['tab:green']
DRIFT_COLOR: str = TABLEAU_COLORS['tab:orange']
TRAIN_END: float = 5.0  # end of the training period on the time axis of the shift matrix
SHIFT_PATTERNS: tuple = ('Gradual', 'Abrupt', 'Recurring')
SHIFT_TYPES: tuple = (  # (row label, shift size after training, True if the plotted series is the input x)
    ('Interpolation\n(Covariate shift,\nwithin support)', 0.6, True),
    ('Extrapolation\n(Covariate shift,\noutside support)', 2.4, True),
    ('Concept Drift\nP(y | x)', 1.8, False),
)
SHIFT_SOLUTIONS: dict = {  # (row, column) -> P3 solutions of Table 3
    (0, 0): 'P3-1', (0, 1): 'P3-1', (0, 2): 'P3-1',
    (1, 0): 'P3-6, P3-7', (1, 1): 'P3-7', (1, 2): 'P3-7',
    (2, 0): 'P3-2, P3-4', (2, 1): 'P3-2, P3-3, P3-5', (2, 2): 'P3-3, P3-5',
}
PNG_DPI: int = 300

plt.rcParams.update({'svg.fonttype': 'path', 'font.family': 'DejaVu Sans'})


def _box(ax: plt.Axes, cx: float, cy: float, w: float, h: float, text: str, fontsize: float,
         dashed: bool = False, edge: str = EDGE_COLOR) -> None:
    """Draw a rounded box centered at (cx, cy) with centered text."""
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.15',
                                facecolor='white', edgecolor=edge, linewidth=1.6,
                                linestyle='--' if dashed else '-'))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fontsize, linespacing=1.4)


def _arrow(ax: plt.Axes, x0: float, x1: float, y: float) -> None:
    """Draw a horizontal arrow from x0 to x1 at height y."""
    ax.annotate('', xy=(x1, y), xytext=(x0, y),
                arrowprops={'arrowstyle': '->', 'color': 'black', 'lw': 1.6, 'mutation_scale': 22})


def _shift_series(t: np.ndarray, pattern: str, peak: float, wiggle: float) -> np.ndarray:
    """Return a series that changes after the training period by the given temporal pattern."""
    after = t > TRAIN_END
    if pattern == 'Gradual':
        shift = np.where(after, (t - TRAIN_END) / (t[-1] - TRAIN_END) * peak, 0.0)
    elif pattern == 'Abrupt':
        shift = np.where(t > TRAIN_END + 1.5, peak, 0.0)
    elif pattern == 'Recurring':
        shift = np.where(after & (np.floor((t - TRAIN_END) / 1.25) % 2 == 0), peak, 0.0)
    else:
        raise ValueError(f"unknown temporal pattern: {pattern!r}; expected one of {SHIFT_PATTERNS}")
    return wiggle * np.sin(2.2 * t) + shift


def draw_distribution_shift(figsize: tuple = (10.0, 7.5)) -> plt.Figure:
    """Draw the 3x3 matrix of distribution shift type (rows) by temporal pattern (columns).

    Each cell plots the input x (covariate shift rows) or the x-y coefficient (concept drift row) over time,
    with the training range of x as a gray band, the end of the training period as a dotted line,
    and the matching P3 solutions in the upper right corner.
    """
    scale = figsize[0] / REFERENCE_WIDTH
    t = np.linspace(0.0, 10.0, 400)
    fig, axes = plt.subplots(nrows=len(SHIFT_TYPES), ncols=len(SHIFT_PATTERNS), figsize=figsize,
                             sharex=True, sharey=True)
    for i, (row_name, peak, is_input) in enumerate(SHIFT_TYPES):
        for j, pattern in enumerate(SHIFT_PATTERNS):
            ax = axes[i, j]
            if is_input:
                ax.axhspan(-1.0, 1.0, color=EDGE_COLOR, alpha=0.15, lw=0)
            ax.axvline(TRAIN_END, color='black', ls=':', lw=1.0)
            ax.plot(t, _shift_series(t=t, pattern=pattern, peak=peak, wiggle=0.3 if is_input else 0.0),
                    color=OUTPUT_COLOR if is_input else DRIFT_COLOR, lw=1.6)
            ax.text(0.97, 0.95, SHIFT_SOLUTIONS[(i, j)], transform=ax.transAxes, ha='right', va='top',
                    fontsize=FONT_SIZES['text'] * scale,
                    bbox={'facecolor': 'white', 'edgecolor': ACCENT_COLOR, 'boxstyle': 'round'})
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_ylim(-1.5, 3.2)
            if i == 0:
                ax.set_title(pattern, fontsize=FONT_SIZES['axis_label'] * scale)
            if j == 0:
                ax.set_ylabel(row_name, fontsize=FONT_SIZES['text'] * scale, rotation=0, ha='right',
                              va='center', labelpad=10)
            if i == len(SHIFT_TYPES) - 1:
                ax.set_xlabel('Time', fontsize=FONT_SIZES['axis_label'] * scale)
    fig.tight_layout()
    return fig


def draw_output_structure(figsize: tuple = (19.0, 5.6)) -> plt.Figure:
    """Draw (a) shared output representation and (b) output relationship modeling, side by side."""
    scale = figsize[0] / REFERENCE_WIDTH
    fig, (ax_a, ax_b) = plt.subplots(ncols=2, figsize=figsize)
    big, small = FONT_SIZES['box_title'] * scale * 0.8, FONT_SIZES['text'] * scale
    for ax in (ax_a, ax_b):
        ax.set_xlim(0, 13.8)
        ax.set_ylim(-0.6, 6)
        ax.set_aspect('equal')
        ax.axis('off')

    # (a) input -> model -> shared latent factors -> outputs
    _box(ax_a, cx=1.5, cy=3.0, w=2.2, h=1.6, text='Input\nx', fontsize=big)
    _arrow(ax_a, x0=2.6, x1=3.9, y=3.0)
    _box(ax_a, cx=5.0, cy=3.0, w=2.2, h=1.6, text='Model', fontsize=big)
    _arrow(ax_a, x0=6.1, x1=7.4, y=3.0)
    ax_a.add_patch(FancyBboxPatch((7.5, 0.8), 2.6, 4.4, boxstyle='round,pad=0,rounding_size=0.25',
                                  facecolor='white', edgecolor=ACCENT_COLOR, linewidth=1.6, linestyle='--'))
    latent = [(8.8, y) for y in (4.0, 3.0, 2.0)]
    outputs = [(12.0, 5.2 - 0.8 * i) for i in range(6)]
    for lx, ly in latent:
        for ox, oy in outputs:
            ax_a.plot([lx, ox], [ly, oy], color=NODE_COLOR, lw=0.8, alpha=0.6)
    for lx, ly in latent:
        ax_a.add_patch(Circle((lx, ly), 0.3, color=NODE_COLOR))
    for ox, oy in outputs:
        ax_a.add_patch(Circle((ox, oy), 0.27, color=OUTPUT_COLOR))
    ax_a.text(8.8, 0.3, 'Shared latent factors', ha='center', va='center', fontsize=small * 1.1)
    ax_a.text(13.0, 3.0, r'$\hat{y}$', ha='center', va='center', fontsize=big * 1.2)

    # (b) input -> model -> output graph over measurement locations -> outputs
    _box(ax_b, cx=1.5, cy=3.0, w=2.2, h=1.6, text='Input\nx', fontsize=big)
    _arrow(ax_b, x0=2.6, x1=3.9, y=3.0)
    _box(ax_b, cx=5.0, cy=3.0, w=2.2, h=1.6, text='Model', fontsize=big)
    _arrow(ax_b, x0=6.1, x1=7.4, y=3.0)
    center, radius = (9.7, 3.0), 1.7
    ax_b.add_patch(Circle(center, 2.2, facecolor='white', edgecolor=EDGE_COLOR, linewidth=1.6))
    ring = [(center[0] + radius * math.cos(math.pi / 2 + 2 * math.pi * k / 8),
             center[1] + radius * math.sin(math.pi / 2 + 2 * math.pi * k / 8)) for k in range(8)]
    for k, (rx, ry) in enumerate(ring):
        nx, ny = ring[(k + 1) % 8]
        ax_b.plot([rx, nx], [ry, ny], color=NODE_COLOR, lw=1.4)
        ax_b.plot([rx, center[0]], [ry, center[1]], color=NODE_COLOR, lw=1.4)
    for rx, ry in ring + [center]:
        ax_b.add_patch(Circle((rx, ry), 0.25, color=NODE_COLOR))
    ax_b.text(center[0], 0.3, 'Measurement location graph', ha='center', va='center', fontsize=small * 1.1)
    ax_b.text(12.6, 3.0, r'$\hat{y}$', ha='center', va='center', fontsize=big * 1.2)

    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=3.0)
    for ax, label in ((ax_a, '(a) P4 shared output representation'), (ax_b, '(b) P5 output relationship modeling')):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, box.y0 - 0.03, label, ha='center', va='top',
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
