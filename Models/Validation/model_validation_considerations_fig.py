"""Draw the figures of model-validation-considerations-ko.md.

Fig 1 shows the eight categories of the considerations under the train-to-test gap and the test-to-deploy gap,
in the order of the model development flow, and the items under each.
Fig 2 shows schematic learning curves of an overfitted and an underfitted model.
Fig 3 shows the three cases of a row outside the training data: range, combination, and density.
Each figure is saved as svg or png, whichever file is smaller, and the other format is removed.
The largest text of Fig 1, its category headings, is shown at the body text size of the document,
and the margin of Fig 1 on each of its four sides equals that text size.
The fonts of Fig 2 and Fig 3 are scaled so that, shown at the same width as Fig 1, their text has the size Fig 1 text has before that reduction.

Changelog:
    0.2.0: removed the split design figure; its content moved to Table 3 of the document.
    0.3.0: Fig 1 is cut at its drawn pixels, with a margin on all four sides equal to its largest text size.
    0.4.0: Fig 3 groups the categories under the train-to-test gap and the test-to-deploy gap.
"""
__author__ = 'yRocket'
__version__ = "0.4.1+20261208"  # Semantic Versioning: Major.Minor.Patch+YYYYMMDD

import argparse
import pathlib
import sys
from typing import Union

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.transforms
import numpy as np
from scipy.spatial import ConvexHull

__all__ = ['draw_category_tree', 'draw_learning_curves', 'draw_input_regions', 'save_smaller']

FONT_SIZES: dict = {'text': 12.0, 'axis_label': 14.0, 'text_box': 12.0, 'pane_caption': 14.0}  # points
REFERENCE_WIDTH: float = 10.0  # the width FONT_SIZES was chosen for
CURVES_FIGSIZE: tuple = (10.0, 4.4)
REGIONS_FIGSIZE: tuple = (12.0, 4.6)
TABLEAU: dict = matplotlib.colors.TABLEAU_COLORS
LABELS: dict = {'train': 'Training', 'validation': 'Validation'}
COLORS: dict = {'train': TABLEAU['tab:blue'], 'validation': TABLEAU['tab:red'],
                'point': TABLEAU['tab:gray'], 'new': TABLEAU['tab:red'], 'frame': TABLEAU['tab:gray']}

TREE_FIGSIZE: tuple = (10.0, 10.0)
TREE_HEADING_RATIO: float = 1.3  # category heading size over item size
BODY_FONT_PX: float = 16.0  # body text size of the document on GitHub
TREE_SHOWN_WIDTH_PX: float = 700.0  # width attribute of the Fig 1 <img> in the document
GAPS: dict = {  # each gap holds its categories in the order of the model development flow
    'Train-to-Test Gap': {
        '1. Evaluation Gap': ['Data Leakage', 'Sampling and Split Design', 'Time-Series Checks'],
        '2. Train-Validation Gap': ['Overfitting and Underfitting'],
        '3. Adaptivity Gap': ['Model Selection Bias and Test Set Reuse'],
        '4. Statistical Significance': ['Model Stability'],
        '5. Baseline Comparison': ['Baseline Comparison'],
    },
    'Test-to-Deploy Gap': {
        '6. Generalization Gap': ['Performance Uncertainty'],
        '7. Performance Reliability': ['Subgroup Performance', 'Residual Analysis', 'Predictive Uncertainty and Calibration'],
        '8. Distribution Gap': ['Extrapolation Capability', 'Distribution Shift', 'Robustness'],
    },
}
CATEGORIES: dict = {category: items for categories in GAPS.values() for category, items in categories.items()}
CATEGORY_COLORS: tuple = (TABLEAU['tab:blue'], TABLEAU['tab:green'], TABLEAU['tab:orange'], TABLEAU['tab:cyan'],
                          TABLEAU['tab:brown'], TABLEAU['tab:red'], TABLEAU['tab:olive'], TABLEAU['tab:purple'])
BOX_FACE: str = '#f2f4f7'
LINE_COLOR: str = '#5d6874'

# Schematic error curves: error(n) = level + amplitude * exp(-n / scale) on n in [0, 1]
CURVES: dict = {
    '(a) Overfitting\nlow training error, large gap': {
        'validation': (0.55, 0.35, 0.25), 'train': (0.40, -0.30, 0.35)},
    '(b) Underfitting\nboth errors high, small gap': {
        'validation': (0.80, 0.15, 0.30), 'train': (0.74, -0.22, 0.35)},
}

# Training rows (x1, x2) and one new row per panel, chosen to show each case
RANGE_POINTS: np.ndarray = np.array([[0.15, 0.80], [0.30, 0.65], [0.60, 0.78], [0.45, 0.50],
                                     [0.22, 0.38], [0.62, 0.30], [0.18, 0.15], [0.55, 0.10]])
RANGE_NEW: tuple = (0.88, 0.55)
COMBINATION_POINTS: np.ndarray = np.array([[0.10, 0.12], [0.30, 0.12], [0.18, 0.40], [0.38, 0.32],
                                           [0.32, 0.22], [0.52, 0.55], [0.62, 0.85], [0.72, 0.75]])
COMBINATION_NEW: tuple = (0.18, 0.80)
DENSITY_CLUSTERS: tuple = (((0.20, 0.72), 0.14), ((0.58, 0.25), 0.14))  # (centre, radius)
DENSITY_POINTS: np.ndarray = np.array([[0.12, 0.78], [0.24, 0.84], [0.30, 0.72], [0.18, 0.64],
                                       [0.50, 0.30], [0.62, 0.36], [0.68, 0.22], [0.56, 0.14]])
DENSITY_NEW: tuple = (0.40, 0.48)


def save_smaller(figure: plt.Figure, output_folder: pathlib.Path, stem: str,
                 bbox_inches: Union[str, matplotlib.transforms.Bbox] = 'tight') -> pathlib.Path:
    """Save the figure as svg and png, keep the smaller file, and delete the other.

    bbox_inches is the saved part of the figure: 'tight', or a Bbox in inches.
    Returns the path of the kept file.
    """
    if not (bbox_inches == 'tight' or isinstance(bbox_inches, matplotlib.transforms.Bbox)):
        raise ValueError(f"bbox_inches must be 'tight' or a Bbox: {bbox_inches=}")
    output_folder.mkdir(parents=True, exist_ok=True)
    paths = {ext: output_folder / f"{stem}.{ext}" for ext in ('svg', 'png')}
    figure.savefig(paths['svg'], bbox_inches=bbox_inches)  # svg.fonttype stays 'path'
    figure.savefig(paths['png'], dpi=300, bbox_inches=bbox_inches)
    sizes = {ext: path.stat().st_size for ext, path in paths.items()}
    if min(sizes.values()) == 0:
        raise RuntimeError(f"an empty figure file was written: {sizes}")
    kept = min(sizes, key=sizes.get)
    for ext, path in paths.items():
        if ext != kept:
            path.unlink()
    return paths[kept]


FONT_MATCH_TOLERANCE: float = 0.005  # relative error of the matched text size
FONT_MATCH_ROUNDS: int = 5
INK_DPI: float = 300.0  # resolution at which the drawn pixels of Fig 1 are found
INK_WHITE_LEVEL: int = 250  # a channel below this value counts as drawn


def _apply_fonts(scale: float) -> float:
    """Set the font sizes to FONT_SIZES times the scale and return the scale."""
    plt.rcParams.update({'font.size': FONT_SIZES['text'] * scale,
                         'axes.labelsize': FONT_SIZES['axis_label'] * scale,
                         'svg.fonttype': 'path'})
    return scale


def draw_category_tree(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 1: the eight categories as boxes under their two gaps, with their items listed under each.

    Returns the path of the saved figure.
    """
    if len(CATEGORY_COLORS) < len(CATEGORIES):
        raise ValueError(f"{len(CATEGORIES)} categories but only {len(CATEGORY_COLORS)} colors.")
    text_factor = 1.0
    for _ in range(FONT_MATCH_ROUNDS):
        figure = _build_category_tree(text_factor=text_factor)
        heading_pt = FONT_SIZES['axis_label'] * TREE_HEADING_RATIO * TREE_FIGSIZE[0] / REFERENCE_WIDTH * text_factor
        margin = heading_pt / 72.0  # inches; the margin equals the largest text size
        box = _ink_box(figure).padded(margin)
        shown_px = heading_pt * TREE_SHOWN_WIDTH_PX / (box.width * 72.0)
        factor = BODY_FONT_PX / shown_px
        if abs(factor - 1.0) < FONT_MATCH_TOLERANCE:
            break
        plt.close(figure)
        text_factor *= factor
    else:
        raise RuntimeError(f"the largest text of Fig 1 did not reach {BODY_FONT_PX} px: {factor=}")
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig1-categories', bbox_inches=box)
    plt.close(figure)
    return path


def _build_category_tree(text_factor: float = 1.0) -> plt.Figure:
    """Build the figure of Fig 1 without saving it.

    text_factor multiplies every text size of Fig 1; the layout and the line widths stay the same.
    """
    if text_factor <= 0.0:
        raise ValueError(f"text_factor must be positive: {text_factor=}")
    scale = _apply_fonts(scale=TREE_FIGSIZE[0] / REFERENCE_WIDTH)
    text_scale = scale * text_factor
    rows = len(GAPS) * 1.4 + len(CATEGORIES) * 1.6 + sum(len(items) for items in CATEGORIES.values()) + 1.0
    figure, axes = plt.subplots(figsize=TREE_FIGSIZE)
    axes.set_xlim(0.0, 10.0)
    axes.set_ylim(-rows, 0.6)
    axes.axis('off')
    axes.text(0.1, 0.0, 'Train-to-Test and Test-to-Deploy Gap Taxonomy', ha='left', va='center',
              fontsize=FONT_SIZES['axis_label'] * text_scale, fontweight='bold')
    colors = iter(CATEGORY_COLORS)
    y = -1.4
    for gap, categories in GAPS.items():
        axes.text(0.1, y, gap, ha='left', va='center', fontsize=FONT_SIZES['axis_label'] * text_scale,
                  fontweight='bold', color=LINE_COLOR)
        gap_y = y
        y -= 1.2
        category_ys = []
        for category, items in categories.items():
            category_ys.append(y)
            color = next(colors)
            axes.add_patch(plt.Rectangle((1.0, y - 0.45), 8.8, 0.9, facecolor=BOX_FACE, edgecolor='none'))
            axes.add_patch(plt.Rectangle((1.0, y - 0.45), 0.12, 0.9, facecolor=color, edgecolor='none'))
            axes.text(1.35, y, category, ha='left', va='center',
                      fontsize=FONT_SIZES['axis_label'] * TREE_HEADING_RATIO * text_scale, fontweight='bold')
            axes.plot([0.5, 1.0], [y, y], color=LINE_COLOR, linewidth=1.2)
            item_ys = [y - 1.0 - index for index in range(len(items))]
            axes.plot([1.6, 1.6], [y - 0.45, item_ys[-1]], color=LINE_COLOR, linewidth=1.2)
            for item, item_y in zip(items, item_ys):
                axes.plot([1.6, 2.0], [item_y, item_y], color=LINE_COLOR, linewidth=1.2)
                axes.text(2.2, item_y, item, ha='left', va='center', fontsize=FONT_SIZES['axis_label'] * text_scale)
            y = item_ys[-1] - 1.4
        axes.plot([0.5, 0.5], [gap_y - 0.4, category_ys[-1]], color=LINE_COLOR, linewidth=1.2)
    return figure


def _ink_box(figure: plt.Figure) -> matplotlib.transforms.Bbox:
    """Return the box in inches around every drawn, non-white pixel of the figure.

    The tight box of savefig holds the full text boxes and the axes area, so its margins differ by side;
    this box follows the drawn ink, so a margin added to it is the same on all four sides.
    """
    figure.set_dpi(INK_DPI)
    figure.canvas.draw()
    pixels = np.asarray(figure.canvas.buffer_rgba())[..., :3]
    ink = (pixels < INK_WHITE_LEVEL).any(axis=2)
    rows = np.flatnonzero(ink.any(axis=1))
    columns = np.flatnonzero(ink.any(axis=0))
    if rows.size == 0:
        raise RuntimeError("the figure has no drawn pixel")
    if rows[0] == 0 or columns[0] == 0 or rows[-1] == ink.shape[0] - 1 or columns[-1] == ink.shape[1] - 1:
        raise RuntimeError("the drawing touches the edge of the figure; enlarge the figure size")
    height = ink.shape[0]
    return matplotlib.transforms.Bbox.from_extents(columns[0] / INK_DPI, (height - 1 - rows[-1]) / INK_DPI,
                                                   (columns[-1] + 1) / INK_DPI, (height - rows[0]) / INK_DPI)


def _saved_width(figure: plt.Figure) -> float:
    """Return the width in inches of the file that savefig(bbox_inches='tight') writes: the tight box plus its pads."""
    width = figure.get_tightbbox(figure.canvas.get_renderer()).width
    if width <= 0.0:
        raise RuntimeError(f"the figure has an empty bounding box: {width=}")
    return width + 2.0 * plt.rcParams['savefig.pad_inches']


def _match_tree_text(build, width: float) -> plt.Figure:
    """Build a figure whose text, shown at the width of Fig 1, has the size of the Fig 1 text.

    A figure saved with bbox_inches='tight' is cropped, and the document shows every figure at one width.
    The shown text size is then the font size over the saved width, so the scale is corrected until the
    saved width of the figure, divided by its scale, equals that of Fig 1.
    """
    reference = _build_category_tree()
    target = _saved_width(reference) / (TREE_FIGSIZE[0] / REFERENCE_WIDTH)
    plt.close(reference)
    scale = width / REFERENCE_WIDTH
    for _ in range(FONT_MATCH_ROUNDS):
        figure = build(scale)
        factor = _saved_width(figure) / scale / target
        if abs(factor - 1.0) < FONT_MATCH_TOLERANCE:
            return figure
        plt.close(figure)
        scale *= factor
    raise RuntimeError(f"the text size did not match Fig 1 in {FONT_MATCH_ROUNDS} rounds: {factor=}")


def draw_learning_curves(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 2: learning curves of an overfitted and an underfitted model.

    Returns the path of the saved figure.
    """
    figure = _match_tree_text(build=_build_learning_curves, width=CURVES_FIGSIZE[0])
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig2-learning-curves')
    plt.close(figure)
    return path


def _build_learning_curves(scale: float) -> plt.Figure:
    """Build the figure of Fig 2 with the fonts at the given scale, without saving it."""
    _apply_fonts(scale=scale)
    figure, panes = plt.subplots(1, len(CURVES), figsize=CURVES_FIGSIZE)
    sizes = np.linspace(0.0, 1.0, 200)
    for pane, (caption, curves) in zip(panes, CURVES.items()):
        for name, (level, amplitude, decay) in curves.items():
            error = level + amplitude * np.exp(-sizes / decay)
            pane.plot(sizes, error, color=COLORS[name], linewidth=3.0)
            pane.text(1.0, error[-1] + (0.04 if name == 'validation' else -0.06), LABELS[name],
                      ha='right', va='center', color=COLORS[name], fontsize=FONT_SIZES['text_box'] * scale)
        pane.set_xlim(0.0, 1.05)
        pane.set_ylim(0.0, 1.05)
        pane.set_xticks([])
        pane.set_yticks([])
        pane.set_xlabel('Training size')
        pane.set_ylabel('Error')
        for side in ('top', 'right'):
            pane.spines[side].set_visible(False)
        pane.text(0.5, -0.22, caption, transform=pane.transAxes, ha='center', va='top',
                  fontsize=FONT_SIZES['pane_caption'] * scale)
    figure.subplots_adjust(bottom=0.30, wspace=0.25)
    return figure


def draw_input_regions(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 3: a row outside the training data by range, combination, and density.

    Returns the path of the saved figure.
    """
    figure = _match_tree_text(build=_build_input_regions, width=REGIONS_FIGSIZE[0])
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig3-input-regions')
    plt.close(figure)
    return path


def _build_input_regions(scale: float) -> plt.Figure:
    """Build the figure of Fig 3 with the fonts at the given scale, without saving it."""
    _apply_fonts(scale=scale)
    figure, panes = plt.subplots(1, 3, figsize=REGIONS_FIGSIZE)
    panels = (('(a) Range', RANGE_POINTS, RANGE_NEW),
              ('(b) Combination', COMBINATION_POINTS, COMBINATION_NEW),
              ('(c) Density', DENSITY_POINTS, DENSITY_NEW))
    for index, (pane, (caption, points, new)) in enumerate(zip(panes, panels)):
        low, high = points.min(axis=0) - 0.05, points.max(axis=0) + 0.05
        pane.add_patch(plt.Rectangle(tuple(low), *(high - low), fill=False, linestyle='--',
                                     edgecolor=COLORS['frame'], linewidth=1.5))
        if index == 1:
            hull = ConvexHull(points)
            pane.fill(points[hull.vertices, 0], points[hull.vertices, 1], facecolor='#eeeeee',
                      edgecolor=COLORS['frame'], linewidth=1.5)
        if index == 2:
            for centre, radius in DENSITY_CLUSTERS:
                pane.add_patch(plt.Circle(centre, radius, facecolor='#eeeeee', edgecolor='none'))
        pane.scatter(points[:, 0], points[:, 1], s=60 * scale, color=COLORS['point'], zorder=3)
        pane.scatter([new[0]], [new[1]], s=160 * scale, color=COLORS['new'], zorder=4)
        pane.set_xlim(0.0, 1.0)
        pane.set_ylim(0.0, 1.0)
        pane.set_aspect('equal')
        pane.set_xticks([])
        pane.set_yticks([])
        pane.set_xlabel('$x_1$')
        pane.set_ylabel('$x_2$')
        for side in ('top', 'right'):
            pane.spines[side].set_visible(False)
        pane.text(0.5, -0.16, caption, transform=pane.transAxes, ha='center', va='top',
                  fontsize=FONT_SIZES['pane_caption'] * scale)
    handles = [plt.Line2D([], [], marker='o', linestyle='none', color=COLORS['point'], label='Training data'),
               plt.Line2D([], [], marker='o', linestyle='none', color=COLORS['new'], label='New row'),
               plt.Line2D([], [], linestyle='--', color=COLORS['frame'], label='Range of each feature')]
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    figure.subplots_adjust(bottom=0.28, wspace=0.15)
    return figure


def parse_args() -> argparse.Namespace:
    """Read the output folder from the command line."""
    parser = argparse.ArgumentParser(
        prog=pathlib.Path(__file__).name,
        description=f"{pathlib.Path(__file__).name} {__version__}\n"
                    f"Draw Fig 1 to Fig 3 of model-validation-considerations-ko.md.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-v', '--version', action='version', version=__version__)
    parser.add_argument('--output-folder', type=pathlib.Path, required=True,
                        help="folder the figures are written to")
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    return parser.parse_args()


if __name__ == '__main__':
    arguments = parse_args()
    for written in (draw_category_tree(output_folder=arguments.output_folder),
                    draw_learning_curves(output_folder=arguments.output_folder),
                    draw_input_regions(output_folder=arguments.output_folder)):
        print(f"wrote {written}")
