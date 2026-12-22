# Feature-Engineering/Feature-Representation/src/igtd_worked_example.py
"""Recompute and draw the worked examples of the IGTD document on hypothetical feature distances."""

import argparse
import itertools
import pathlib
import sys
from typing import Final

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TABLEAU_COLORS  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

from igtd import IGTD  # noqa: E402

__author__ = 'yRocket'
__version__ = "0.0.0+20261222"  # Semantic Versioning: Major.Minor.Patch+YYYYMMDD
__all__ = ['WorkedExample']


class WorkedExample:
    """Run the search on nine features in three groups and compare it with every arrangement."""

    # One row per feature, one column per sample; A-C, D-F and G-I are the three groups.
    FEATURE_VALUES: Final[tuple[tuple[float, float], ...]] = (
        (0.0, 0.0), (0.12, 0.25), (0.3, 0.5), (3.0, 0.0), (3.2, 0.2), (3.3, 0.4), (6.0, 0.0), (6.2, 0.15), (6.4, 0.4))
    INITIAL_ORDER: Final[tuple[int, ...]] = (0, 4, 7, 5, 2, 6, 8, 3, 1)
    SIDE: Final[int] = 3
    RANDOM_STARTS: Final[int] = 1000
    SEED: Final[int] = 42
    CHUNK: Final[int] = 40_000  # permutations scored at once
    FIGSIZE: Final[tuple[float, float]] = (11.0, 4.2)
    REFERENCE_WIDTH: Final[float] = 11.0  # inches, the width FONT_SIZES was chosen for
    FONT_SIZES: Final[dict[str, float]] = {'text': 12.0, 'axis_label': 14.0, 'pane_caption': 14.0}  # points
    COLORS: Final[tuple[str, ...]] = ('tab:blue', 'tab:green', 'tab:orange')
    FILE_STEM: Final[str] = 'fig4'

    def __init__(self, output_folder: pathlib.Path) -> None:
        self.output_folder = output_folder
        self.X = np.array(self.FEATURE_VALUES).T
        self.scale = self.FIGSIZE[0] / self.REFERENCE_WIDTH

    def search(self, initial_order: np.ndarray) -> IGTD:
        """Run until one full round over the features brings no improving swap."""
        return IGTD(height=self.SIDE, width=self.SIDE, patience=self.X.shape[1],
                    initial_order=initial_order).fit(self.X)

    def every_error(self, model: IGTD) -> np.ndarray:
        """Return the L1 rank error of each of the 9! arrangements."""
        count = self.X.shape[1]
        rows, columns = np.triu_indices(count, k=1)
        permutations = np.array(list(itertools.permutations(range(count))))
        return np.concatenate([
            np.abs(model.R_[part[:, rows], part[:, columns]] - model.Q_[rows, columns]).sum(axis=1)
            for part in np.array_split(permutations, len(permutations) // self.CHUNK + 1)])

    def run(self) -> None:
        """Print every number the document quotes and write the figure."""
        model = self.search(initial_order=np.array(self.INITIAL_ORDER))
        errors = self.every_error(model=model)
        print('pixel ranks Q:', sorted(set(model.Q_[np.triu_indices(9, k=1)].tolist())))
        print('history:', model.history_)
        print('order:', ''.join('ABCDEFGHI'[feature] for feature in model.order_))
        print(f'all arrangements: count={len(errors)}, min={errors.min()}, mean={errors.mean():.1f}, '
              f'max={errors.max()}, at the minimum={int((errors <= errors.min() + 1e-9).sum())}')
        rng = np.random.default_rng(self.SEED)
        finals = np.array([self.search(initial_order=rng.permutation(9)).history_[-1]
                           for _ in range(self.RANDOM_STARTS)])
        print(f'random starts: count={len(finals)}, mean={finals.mean():.1f}, max={finals.max()}, '
              f'reaching the minimum={np.mean(finals <= errors.min() + 1e-9):.3f}')
        print(self.draw(model=model, minimum=float(errors.min())))

    def draw(self, model: IGTD, minimum: float) -> pathlib.Path:
        """Write the figure as SVG or PNG, whichever is smaller."""
        plt.rcParams.update({'font.size': self.FONT_SIZES['text'] * self.scale, 'svg.hashsalt': self.FILE_STEM,
                             'axes.labelsize': self.FONT_SIZES['axis_label'] * self.scale})
        fig = plt.figure(figsize=self.FIGSIZE)
        boxes = {'(a) Initial arrangement': (0.02, 0.26, 0.24, 0.66), '(b) Final arrangement': (0.31, 0.26, 0.24, 0.66),
                 '(c) Rank error': (0.66, 0.26, 0.32, 0.66)}
        axes = [fig.add_axes(box) for box in boxes.values()]
        self._grid(ax=axes[0], order=np.array(self.INITIAL_ORDER))
        self._grid(ax=axes[1], order=model.order_)
        axes[2].plot(model.history_, color=TABLEAU_COLORS['tab:blue'], marker='o', label='Local search')
        axes[2].axhline(minimum, color=TABLEAU_COLORS['tab:red'], linestyle='--', label='Global minimum')
        axes[2].set(xlabel='Iteration', ylabel='L1 rank error', ylim=(0, None))
        axes[2].legend()
        for caption, (left, _, width, _) in boxes.items():
            fig.text(left + width / 2, 0.05, caption, ha='center',
                     fontsize=self.FONT_SIZES['pane_caption'] * self.scale)
        return self._save(fig=fig)

    def _grid(self, ax: plt.Axes, order: np.ndarray) -> None:
        for pixel, feature in enumerate(order):
            row, column = divmod(pixel, self.SIDE)
            ax.add_patch(plt.Rectangle((column, row), 0.96, 0.96, alpha=0.45,
                                       facecolor=TABLEAU_COLORS[self.COLORS[feature // self.SIDE]]))
            ax.text(column + 0.48, row + 0.48, 'ABCDEFGHI'[feature], ha='center', va='center')
        ax.set(xlim=(0, self.SIDE), ylim=(self.SIDE, 0), aspect='equal')
        ax.axis('off')

    def _save(self, fig: plt.Figure) -> pathlib.Path:
        """Crop to the drawn pixels plus a margin of the largest font size on every side, then keep one format."""
        fig.canvas.draw()
        drawn = np.asarray(fig.canvas.buffer_rgba())[..., :3].min(axis=2) < 255
        rows, columns = np.flatnonzero(drawn.any(axis=1)), np.flatnonzero(drawn.any(axis=0))
        height, width = drawn.shape
        if rows[0] == 0 or columns[0] == 0 or rows[-1] == height - 1 or columns[-1] == width - 1:
            raise ValueError('the drawing touches the edge of the figure, so a label is cut off')
        margin = max(self.FONT_SIZES.values()) * self.scale / 72
        box = Bbox([[columns[0] / fig.dpi - margin, (height - 1 - rows[-1]) / fig.dpi - margin],
                    [(columns[-1] + 1) / fig.dpi + margin, (height - rows[0]) / fig.dpi + margin]])
        self.output_folder.mkdir(parents=True, exist_ok=True)
        paths = {suffix: self.output_folder / f'{self.FILE_STEM}.{suffix}' for suffix in ('svg', 'png')}
        fig.savefig(paths['svg'], bbox_inches=box, metadata={'Date': None})
        fig.savefig(paths['png'], bbox_inches=box, dpi=300)
        plt.close(fig)
        smaller = min(paths.values(), key=lambda path: path.stat().st_size)
        for path in paths.values():
            if path != smaller:
                path.unlink()
        return smaller


def parse_args() -> argparse.Namespace:
    script = pathlib.Path(__file__).name
    parser = argparse.ArgumentParser(
        prog=script, usage=f'{script} {__version__}\n       {script} --output-folder <FOLDER>',
        description='Recompute the worked example of the IGTD document and draw its figure.')
    parser.add_argument('-v', '--version', action='version', version=__version__)
    parser.add_argument('--output-folder', type=pathlib.Path, required=True, help='folder that receives the figure')
    if len(sys.argv) == 1:
        parser.print_help()
        parser.exit(status=2)
    args = parser.parse_args()
    if args.output_folder.exists() and not args.output_folder.is_dir():
        parser.print_help()
        parser.exit(status=2, message=f'error: not a folder: {args.output_folder}\n')
    return args


if __name__ == '__main__':
    WorkedExample(output_folder=parse_args().output_folder).run()
