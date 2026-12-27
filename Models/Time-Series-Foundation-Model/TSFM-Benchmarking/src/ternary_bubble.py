"""Draw a ternary bubble chart of s = A + B + C.

The position of a bubble is (A/s, B/s, C/s) and its area is proportional to s.
Input CSV columns: model, A, B, C (0-100 each), gate (pass or fail), label_side (left, right or bottom).
A row with a blank score (N/A) or with s = 0 has no position; it is reported on stderr and not drawn.
"""
import argparse
import csv
import math
import pathlib
import sys
from typing import NamedTuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon
from matplotlib.transforms import Bbox

__author__ = 'yRocket'
__version__ = "0.0.0+20261227"  # Semantic Versioning: Major.Minor.Patch+YYYYMMDD
__all__ = ['Row', 'TernaryBubbleChart', 'read_rows']

SCORE_MAX: float = 100.0
LABEL_SIDES: tuple = ('left', 'right', 'bottom')
GATE_COLORS: dict = {'pass': '#0173b2', 'fail': '#de8f05'}  # first two of the Seaborn colorblind palette
FONT_SIZES: dict = {'text': 12.0, 'axis_label': 14.0}  # points


class Row(NamedTuple):
    model: str
    a: float
    b: float
    c: float
    gate: str
    label_side: str

    @property
    def s(self) -> float:
        return self.a + self.b + self.c


def read_rows(path: pathlib.Path) -> list:
    """Read the scores, raise on an invalid value, and report the rows that cannot be drawn."""
    rows: list = []
    with path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            name = r['model']
            if any(not r[k].strip() for k in 'ABC'):
                print(f"not drawn: {name}: N/A in A, B or C", file=sys.stderr)
                continue
            row = Row(model=name, a=float(r['A']), b=float(r['B']), c=float(r['C']),
                      gate=r['gate'].strip(), label_side=r['label_side'].strip())
            if not all(0 <= v <= SCORE_MAX for v in (row.a, row.b, row.c)):
                raise ValueError(f"{name}: A, B and C must be within 0-{SCORE_MAX:g}")
            if row.gate not in GATE_COLORS:
                raise ValueError(f"{name}: gate {row.gate!r} not in {tuple(GATE_COLORS)}")
            if row.label_side not in LABEL_SIDES:
                raise ValueError(f"{name}: label_side {row.label_side!r} not in {LABEL_SIDES}")
            if row.s == 0:
                print(f"not drawn: {name}: s = 0", file=sys.stderr)
                continue
            rows.append(row)
    if not rows:
        raise ValueError(f"no row to draw in {path}")
    return sorted(rows, key=lambda row: -row.s)  # large bubbles first, so small ones stay visible


class TernaryBubbleChart:
    INK: str = '#0f172a'
    MUTED: str = '#64748b'
    GRID: str = '#e2e8f0'
    AXIS: str = '#94a3b8'
    RADIUS_MAX: float = 0.075  # radius at s = 300, in units of the triangle side
    HEIGHT: float = math.sqrt(3) / 2

    def __init__(self, rows: list, note: str = '', figsize: tuple = (9.0, 9.0)):
        self.rows = rows
        self.note = note
        self.figsize = figsize

    @classmethod
    def xy(cls, a: float, b: float, c: float) -> tuple:
        s = a + b + c
        return (c + a / 2) / s, cls.HEIGHT * a / s

    @classmethod
    def radius(cls, s: float) -> float:
        return cls.RADIUS_MAX * math.sqrt(s / (3 * SCORE_MAX))

    def _draw_frame(self, ax: plt.Axes) -> None:
        tick = 0.02
        dx, dy = tick / 2, tick * self.HEIGHT
        for i in range(1, 5):
            t = i / 5
            label = f'{100 * t:.0f}'
            # A is read on the right edge, B on the left edge, C on the bottom edge
            for p, q, end, (ox, oy), ha, va in (
                    (self.xy(t, 1 - t, 0), self.xy(t, 0, 1 - t), 1, (tick, 0), 'left', 'center'),
                    (self.xy(0, t, 1 - t), self.xy(1 - t, t, 0), 1, (-dx, dy), 'right', 'bottom'),
                    (self.xy(1 - t, 0, t), self.xy(0, 1 - t, t), 1, (-dx, -dy), 'center', 'top')):
                ax.plot([p[0], q[0]], [p[1], q[1]], color=self.GRID, lw=1, zorder=1)
                ax.plot([q[0], q[0] + ox], [q[1], q[1] + oy], color=self.AXIS, lw=1, zorder=1)
                ax.text(q[0] + 1.5 * ox, q[1] + 1.5 * oy, label, color=self.MUTED, ha=ha, va=va)
        ax.add_patch(Polygon([self.xy(1, 0, 0), self.xy(0, 1, 0), self.xy(0, 0, 1)],
                             fill=False, ec=self.AXIS, lw=1.5, zorder=2))
        size = FONT_SIZES['axis_label']
        for x, y, name, ha in ((0.5, self.HEIGHT + 0.055, 'A. Prediction', 'center'),
                               (-0.12, -0.10, 'B. Small Data', 'left'),
                               (1.12, -0.10, 'C. Small System', 'right')):
            ax.text(x, y, name, fontsize=size, fontweight='bold', color=self.INK, ha=ha, va='center')
            ax.text(x, y - 0.035, f'{name[0]}/s = 100%', color=self.MUTED, ha=ha, va='center')
        for x, y, name, angle in ((0.15, 0.49, 'B/s (%)', 60), (0.85, 0.49, 'A/s (%)', -60), (0.5, -0.10, 'C/s (%)', 0)):
            ax.text(x, y, name, fontsize=size, color=self.MUTED, rotation=angle, ha='center', va='center')

    def _draw_bubbles(self, ax: plt.Axes) -> None:
        points = [(*self.xy(r.a, r.b, r.c), self.radius(r.s), r) for r in self.rows]
        for x, y, radius, row in points:
            ax.add_patch(Circle((x, y), radius, fc=GATE_COLORS[row.gate], ec='white', lw=2, alpha=0.85, zorder=3))
        for x, y, _, row in points:
            # clear the largest bubble that shares this center
            gap = max(p[2] for p in points if math.dist(p[:2], (x, y)) < 0.005) + 0.012
            tx, ty, ha, va = {'left': (x - gap, y, 'right', 'center'), 'right': (x + gap, y, 'left', 'center'),
                              'bottom': (x, y - gap, 'center', 'top')}[row.label_side]
            ax.text(tx, ty, f'{row.model} (s = {row.s:g})', fontweight='bold', color=self.INK, ha=ha, va=va, zorder=4,
                    bbox={'fc': 'white', 'ec': 'none', 'alpha': 0.75, 'pad': 1})

    def _draw_legends(self, ax: plt.Axes) -> None:
        top = self.HEIGHT + 0.10
        ax.text(-0.12, top, 'Bubble area: s = A + B + C', color=self.MUTED, va='center')
        x = -0.12
        for s in (100, 200, 300):
            r = self.radius(s)
            ax.add_patch(Circle((x + r, top - 0.115), r, fill=False, ec=self.AXIS, lw=1.5))
            ax.text(x + r, top - 0.115, f'{s}', color=self.MUTED, ha='center', va='center')
            x += 2 * r + 0.02
        ax.text(0.92, top, 'Hard gate', color=self.MUTED, va='center')
        for i, (gate, color) in enumerate(GATE_COLORS.items()):
            y = top - 0.05 * (i + 1)
            ax.add_patch(Circle((0.935, y), 0.014, fc=color, ec='none'))
            ax.text(0.965, y, gate.capitalize(), color=self.INK, va='center')
        if self.note:
            ax.text(0.5, -0.20, self.note, color=self.INK, fontweight='bold', ha='center', va='center')

    def save(self, path: pathlib.Path) -> None:
        plt.rcParams.update({'font.size': FONT_SIZES['text'], 'svg.fonttype': 'path', 'svg.hashsalt': 'ternary'})
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(-0.2, 1.2), ylim=(-0.3, 1.1), aspect='equal')
        ax.axis('off')
        self._draw_frame(ax=ax)
        self._draw_bubbles(ax=ax)
        self._draw_legends(ax=ax)
        fig.savefig(path, bbox_inches=self._crop(fig=fig), metadata={'Date': None})
        plt.close(fig)

    @staticmethod
    def _crop(fig: plt.Figure) -> Bbox:
        """Return the drawn area plus an equal margin of the largest font size on every side, in inches."""
        fig.canvas.draw()
        inked = (np.asarray(fig.canvas.buffer_rgba())[..., :3] < 255).any(axis=2)
        ys, xs = np.where(inked)
        height, width = inked.shape
        if xs.min() == 0 or ys.min() == 0 or xs.max() == width - 1 or ys.max() == height - 1:
            raise RuntimeError('a mark or a label runs off the figure')
        pad = max(FONT_SIZES.values()) / 72
        return Bbox.from_extents(xs.min() / fig.dpi - pad, (height - 1 - ys.max()) / fig.dpi - pad,
                                 (xs.max() + 1) / fig.dpi + pad, (height - ys.min()) / fig.dpi + pad)


def parse_args() -> argparse.Namespace:
    script = pathlib.Path(__file__).name
    parser = argparse.ArgumentParser(description=f'{script} {__version__}\n\n{__doc__}',
                                     usage=f'{script} {__version__}\n  python {script} --input <CSV> --output <SVG>',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-v', '--version', action='version', version=__version__)
    parser.add_argument('--input', type=pathlib.Path, required=True, help='CSV file of the scores')
    parser.add_argument('--output', type=pathlib.Path, required=True, help='SVG file to write')
    parser.add_argument('--note', default='', help='text drawn below the chart')
    if len(sys.argv) == 1:
        parser.print_help()
        parser.exit()
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f'--input is not a file: {args.input}')
    if args.output.suffix != '.svg' or not args.output.parent.is_dir():
        parser.error(f'--output must be an .svg file in an existing folder: {args.output}')
    return args


if __name__ == '__main__':
    cli = parse_args()
    TernaryBubbleChart(rows=read_rows(path=cli.input), note=cli.note).save(path=cli.output)
