# Feature-Engineering/Feature-Space-Representation/src/arrangement_sensitivity.py
"""Draw how two arrangements of the same features put different features inside one CNN kernel."""

import argparse
import pathlib
import sys
from typing import Final

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

matplotlib.use('Agg')

__author__ = 'yRocket'
__version__ = "0.0.3+20261222"  # Semantic Versioning: Major.Minor.Patch+YYYYMMDD
__all__ = ['ArrangementSensitivity']


class ArrangementSensitivity:
    """Render one feature vector, its two arrangements, and the kernel contents of each."""

    WIDTH: Final[int] = 922  # drawing units; 100 units make one inch
    HEIGHT: Final[int] = 692
    REFERENCE_WIDTH: Final[float] = 9.22  # inches, the width FONT_SIZES was chosen for
    FONT_SIZES: Final[dict[str, float]] = {'text': 12.0, 'heading': 14.0, 'formula': 18.0}  # points
    FILE_NAME: Final[str] = 'fig1.svg'

    CARD: Final[str] = 'none'  # transparent, so the page background shows through
    LINE: Final[str] = '#8b949e'
    TEXT: Final[str] = '#1f2328'  # on a light page
    TEXT_ON_DARK: Final[str] = '#f0f6fc'  # on a dark page, switched by the style sheet inside the SVG
    DARK: Final[str] = '#1f2a37'
    KERNEL: Final[str] = '#e53935'
    GROUP_COLORS: Final[dict[str, str]] = {'ABC': '#d6e4ff', 'DEF': '#d5eddf', 'GHI': '#fde3c8'}

    FEATURES: Final[str] = 'ABCDEFGHI'
    ARRANGEMENTS: Final[tuple[tuple[str, ...], ...]] = (('ABC', 'DEF', 'GHI'), ('AEH', 'FCG', 'IDB'))
    PANEL_CENTERS: Final[tuple[float, ...]] = (235.5, 686.5)
    KERNEL_SIZE: Final[int] = 2
    PITCH: Final[int] = 54  # distance between neighbouring pixels
    PIXEL: Final[int] = 50
    GRID_TOP: Final[int] = 200

    def __init__(self, output_folder: pathlib.Path) -> None:
        self.output_folder = output_folder
        self.figsize = (self.WIDTH / 100, self.HEIGHT / 100)
        self.scale = self.figsize[0] / self.REFERENCE_WIDTH

    def draw(self) -> pathlib.Path:
        """Write the figure into `output_folder` and return its path."""
        # A fixed salt and no date keep the file identical from run to run.
        plt.rcParams.update({'svg.fonttype': 'path', 'svg.hashsalt': self.FILE_NAME})
        fig = plt.figure(figsize=self.figsize)
        self.ax = fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, self.WIDTH), ylim=(self.HEIGHT, 0))
        self.ax.axis('off')
        self._feature_vector()
        for number, (rows, center) in enumerate(zip(self.ARRANGEMENTS, self.PANEL_CENTERS, strict=True), start=1):
            self._panel(number=number, rows=rows, center=center)
        self.ax.plot([20, self.WIDTH - 20], [584, 584], color=self.LINE, linewidth=1)
        self._text(x=20, y=622, text=r'$\hat{y}_1 \neq \hat{y}_2$', role='formula', align='left')
        self._text(x=20, y=662, text='Same data, but the kernel learns a different feature combination',
                   color=self.TEXT, align='left')
        self.output_folder.mkdir(parents=True, exist_ok=True)
        path = self.output_folder / self.FILE_NAME
        fig.savefig(path, transparent=True, metadata={'Date': None})
        plt.close(fig)
        self._add_dark_style(path=path)
        return path

    def _add_dark_style(self, path: pathlib.Path) -> None:
        """Switch the text color when the page around the figure is dark."""
        rules = ''.join(f'[style*="{name}: {self.TEXT}"]{{{name}: {self.TEXT_ON_DARK} !important}}'
                        for name in ('fill', 'stroke'))
        svg = path.read_text(encoding='utf-8')
        if svg.count('</style>') != 1:
            raise ValueError(f'expected one style sheet in {path}')
        path.write_text(svg.replace('</style>', f'@media (prefers-color-scheme: dark){{{rules}}}</style>'),
                        encoding='utf-8')

    def _text(self, x: float, y: float, text: str, role: str = 'text', color: str = TEXT,
              weight: str = 'normal', align: str = 'center') -> None:
        self.ax.text(x, y, text, fontsize=self.FONT_SIZES[role] * self.scale, color=color, weight=weight,
                     ha=align, va='center_baseline')

    def _box(self, x: float, y: float, width: float, height: float, radius: float, face: str, edge: str) -> None:
        self.ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=f'round,pad=0,rounding_size={radius}',
                                         facecolor=face, edgecolor=edge, linewidth=1))

    def _arrow(self, x: float, y: float) -> None:
        self.ax.annotate('', xy=(x, y + 9), xytext=(x, y - 9),
                         arrowprops={'arrowstyle': '->', 'color': self.TEXT, 'linewidth': 1.2,
                                     'shrinkA': 0, 'shrinkB': 0})

    def _color(self, feature: str) -> str:
        return next(color for group, color in self.GROUP_COLORS.items() if feature in group)

    def _feature_vector(self) -> None:
        self._text(x=20, y=31, text='Same 1D feature vector', color=self.TEXT, align='left')
        center = self.WIDTH / 2
        for index, feature in enumerate(self.FEATURES):
            x = center + (index - (len(self.FEATURES) - 1) / 2) * 46
            color = self._color(feature=feature)
            self._box(x=x - 18, y=56, width=36, height=36, radius=6, face=color, edge=color)
            self._text(x=x, y=74, text=feature, color=self.DARK, weight='bold')
        self._arrow(x=center, y=117)

    def _panel(self, number: int, rows: tuple[str, ...], center: float) -> None:
        if sorted(''.join(rows)) != sorted(self.FEATURES):
            raise ValueError(f"arrangement {number} does not hold every feature once: {rows=}")
        left = center - (len(rows) * self.PITCH - (self.PITCH - self.PIXEL)) / 2
        self._text(x=center, y=168, text=f'Arrangement {number}', role='heading', weight='bold')
        for row, features in enumerate(rows):
            for column, feature in enumerate(features):
                x, y = left + column * self.PITCH, self.GRID_TOP + row * self.PITCH
                self.ax.add_patch(Rectangle((x, y), self.PIXEL, self.PIXEL, facecolor=self._color(feature=feature)))
                self._text(x=x + self.PIXEL / 2, y=y + self.PIXEL / 2, text=feature, role='heading', color=self.DARK)
        side = self.KERNEL_SIZE * self.PITCH
        self.ax.add_patch(Rectangle((left - 2, self.GRID_TOP - 2), side, side, facecolor='none',
                                    edgecolor=self.KERNEL, linewidth=2.4, linestyle=(0, (2.2, 1.2))))
        inside = ', '.join(''.join(features[:self.KERNEL_SIZE] for features in rows[:self.KERNEL_SIZE]))
        self._text(x=center, y=388, text=f'Inside kernel: {inside}', color=self.TEXT)
        self._arrow(x=center, y=418)
        self._box(x=center - 215.5, y=437, width=431, height=52, radius=10, face=self.CARD, edge=self.LINE)
        self._text(x=center, y=463, text='2D CNN', role='heading')
        self._arrow(x=center, y=509)
        self._text(x=center, y=543, text=f'Prediction {number}', role='heading', weight='bold')


def parse_args() -> argparse.Namespace:
    script = pathlib.Path(__file__).name
    parser = argparse.ArgumentParser(
        prog=script, usage=f'{script} {__version__}\n       {script} --output-folder <FOLDER>',
        description='Draw how the arrangement of features changes the content of a CNN kernel.')
    parser.add_argument('-v', '--version', action='version', version=__version__)
    parser.add_argument('--output-folder', type=pathlib.Path, required=True, help='folder that receives the SVG file')
    if len(sys.argv) == 1:
        parser.print_help()
        parser.exit(status=2)
    args = parser.parse_args()
    if args.output_folder.exists() and not args.output_folder.is_dir():
        parser.print_help()
        parser.exit(status=2, message=f'error: not a folder: {args.output_folder}\n')
    return args


if __name__ == '__main__':
    cli = parse_args()
    print(ArrangementSensitivity(output_folder=cli.output_folder).draw())
