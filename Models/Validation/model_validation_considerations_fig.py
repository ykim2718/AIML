"""Draw the figures of model-validation-considerations-ko.md.

Fig 1 shows the three categories of the considerations and the items under each.
Fig 2 shows which validation split to choose for each data structure.
Fig 3 shows schematic learning curves of an overfitted and an underfitted model.
Fig 4 shows the three cases of an input outside the training data: range, combination, and density.
Each figure is saved as svg or png, whichever file is smaller, and the other format is removed.
The fonts of Fig 3 and Fig 4 are scaled so that, shown at the same width as Fig 1, their text has the size of Fig 1.
"""
__author__ = 'yRocket'
__version__ = "0.1.2+20261207"  # Semantic Versioning: Major.Minor.Patch+YYYYMMDD

import argparse
import pathlib
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

__all__ = ['draw_category_tree', 'draw_split_design', 'draw_learning_curves', 'draw_input_regions', 'save_smaller']

FONT_SIZES: dict = {'text': 12.0, 'axis_label': 14.0, 'text_box': 12.0, 'pane_caption': 14.0}  # points
REFERENCE_WIDTH: float = 10.0  # the width FONT_SIZES was chosen for
CURVES_FIGSIZE: tuple = (10.0, 4.4)
REGIONS_FIGSIZE: tuple = (12.0, 4.6)
TABLEAU: dict = matplotlib.colors.TABLEAU_COLORS
LABELS: dict = {'train': 'Training', 'validation': 'Validation'}
COLORS: dict = {'train': TABLEAU['tab:blue'], 'validation': TABLEAU['tab:red'],
                'point': TABLEAU['tab:gray'], 'new': TABLEAU['tab:red'], 'frame': TABLEAU['tab:gray']}

TREE_FIGSIZE: tuple = (10.0, 10.0)
SPLIT_FIGSIZE: tuple = (10.0, 7.0)
CATEGORIES: dict = {
    '1. Evaluation Integrity': ['Data Leakage', 'Sampling and Split Design',
                                'Model Selection Bias and Test Set Reuse', 'Baseline Comparison',
                                'Time-Series Checks'],
    '2. Generalization Capability': ['Overfitting and Underfitting', 'Extrapolation Capability',
                                     'Distribution Shift', 'Robustness'],
    '3. Performance Reliability': ['Subgroup Performance', 'Residual Analysis', 'Model Stability',
                                   'Performance Uncertainty', 'Predictive Uncertainty and Calibration'],
}
CATEGORY_COLORS: tuple = (TABLEAU['tab:blue'], TABLEAU['tab:green'], TABLEAU['tab:purple'])
SPLITS: tuple = (('Independent samples', 'Random K-Fold'), ('Class imbalance', 'Stratified K-Fold'),
                 ('Group dependency', 'Group K-Fold'), ('Temporal dependency', 'Time-Series Split'),
                 ('Spatial dependency', 'Spatial Block CV'), ('Unseen input regions', 'Predictor-Space Block CV'))
BOX_FACE: str = '#f2f4f7'
LINE_COLOR: str = '#5d6874'

# Schematic error curves: error(n) = level + amplitude * exp(-n / scale) on n in [0, 1]
CURVES: dict = {
    '(a) Overfitting\nlow training error, large gap': {
        'validation': (0.55, 0.35, 0.25), 'train': (0.40, -0.30, 0.35)},
    '(b) Underfitting\nboth errors high, small gap': {
        'validation': (0.80, 0.15, 0.30), 'train': (0.74, -0.22, 0.35)},
}

# Training inputs (x1, x2) and one new input per panel, chosen to show each case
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


def save_smaller(figure: plt.Figure, output_folder: pathlib.Path, stem: str) -> pathlib.Path:
    """Save the figure as svg and png, keep the smaller file, and delete the other.

    Returns the path of the kept file.
    """
    output_folder.mkdir(parents=True, exist_ok=True)
    paths = {ext: output_folder / f"{stem}.{ext}" for ext in ('svg', 'png')}
    figure.savefig(paths['svg'], bbox_inches='tight')  # svg.fonttype stays 'path'
    figure.savefig(paths['png'], dpi=300, bbox_inches='tight')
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


def _apply_fonts(scale: float) -> float:
    """Set the font sizes to FONT_SIZES times the scale and return the scale."""
    plt.rcParams.update({'font.size': FONT_SIZES['text'] * scale,
                         'axes.labelsize': FONT_SIZES['axis_label'] * scale,
                         'svg.fonttype': 'path'})
    return scale


def draw_category_tree(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 1: the three categories as boxes with their items listed under each.

    Returns the path of the saved figure.
    """
    if len(CATEGORY_COLORS) < len(CATEGORIES):
        raise ValueError(f"{len(CATEGORIES)} categories but only {len(CATEGORY_COLORS)} colors.")
    figure = _build_category_tree()
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig1-categories')
    plt.close(figure)
    return path


def _build_category_tree() -> plt.Figure:
    """Build the figure of Fig 1 without saving it."""
    scale = _apply_fonts(scale=TREE_FIGSIZE[0] / REFERENCE_WIDTH)
    rows = len(CATEGORIES) * 1.6 + sum(len(items) for items in CATEGORIES.values()) + 1.0
    figure, axes = plt.subplots(figsize=TREE_FIGSIZE)
    axes.set_xlim(0.0, 10.0)
    axes.set_ylim(-rows, 0.6)
    axes.axis('off')
    axes.text(0.1, 0.0, 'Model Validation Considerations', ha='left', va='center',
              fontsize=FONT_SIZES['axis_label'] * scale, fontweight='bold')
    y = -1.2
    category_ys = []
    for (category, items), color in zip(CATEGORIES.items(), CATEGORY_COLORS):
        category_ys.append(y)
        axes.add_patch(plt.Rectangle((1.0, y - 0.45), 8.8, 0.9, facecolor=BOX_FACE, edgecolor='none'))
        axes.add_patch(plt.Rectangle((1.0, y - 0.45), 0.12, 0.9, facecolor=color, edgecolor='none'))
        axes.text(1.35, y, category, ha='left', va='center', fontsize=FONT_SIZES['axis_label'] * 1.3 * scale,
                  fontweight='bold')
        axes.plot([0.5, 1.0], [y, y], color=LINE_COLOR, linewidth=1.2)
        item_ys = [y - 1.0 - index for index in range(len(items))]
        axes.plot([1.6, 1.6], [y - 0.45, item_ys[-1]], color=LINE_COLOR, linewidth=1.2)
        for item, item_y in zip(items, item_ys):
            axes.plot([1.6, 2.0], [item_y, item_y], color=LINE_COLOR, linewidth=1.2)
            axes.text(2.2, item_y, item, ha='left', va='center', fontsize=FONT_SIZES['axis_label'] * scale)
        y = item_ys[-1] - 1.4
    axes.plot([0.5, 0.5], [-0.4, category_ys[-1]], color=LINE_COLOR, linewidth=1.2)
    return figure


def _saved_width(figure: plt.Figure) -> float:
    """Return the width in inches of the file that savefig(bbox_inches='tight') writes: the tight box plus its pads."""
    width = figure.get_tightbbox(figure.canvas.get_renderer()).width
    if width <= 0.0:
        raise RuntimeError(f"the figure has an empty bounding box: {width=}")
    return width + 2.0 * plt.rcParams['savefig.pad_inches']


def _match_fig1_text(build, width: float) -> plt.Figure:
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


def draw_split_design(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 2: each data structure condition with an arrow to the validation split it calls for.

    Returns the path of the saved figure.
    """
    scale = _apply_fonts(scale=SPLIT_FIGSIZE[0] / REFERENCE_WIDTH)
    figure, axes = plt.subplots(figsize=SPLIT_FIGSIZE)
    axes.set_xlim(0.0, 10.0)
    axes.set_ylim(-len(SPLITS) - 0.8, 1.6)
    axes.axis('off')
    font = FONT_SIZES['axis_label'] * scale
    axes.add_patch(plt.Rectangle((2.8, 0.55), 4.4, 0.9, facecolor=BOX_FACE, edgecolor=LINE_COLOR, linewidth=1.5))
    axes.text(5.0, 1.0, 'Validation Split Design', ha='center', va='center', fontsize=font * 1.2, fontweight='bold')
    axes.plot([5.0, 5.0, 0.4], [0.55, 0.2, 0.2], color=LINE_COLOR, linewidth=1.2)
    ys = [-index - 0.4 for index in range(len(SPLITS))]
    axes.plot([0.4, 0.4], [0.2, ys[-1]], color=LINE_COLOR, linewidth=1.2)
    for (condition, split), y in zip(SPLITS, ys):
        axes.plot([0.4, 0.7], [y, y], color=LINE_COLOR, linewidth=1.2)
        axes.add_patch(plt.Rectangle((0.7, y - 0.35), 3.8, 0.7, facecolor=BOX_FACE, edgecolor='none'))
        axes.text(2.6, y, condition, ha='center', va='center', fontsize=font)
        axes.annotate('', xy=(5.4, y), xytext=(4.6, y),
                      arrowprops=dict(arrowstyle='-|>', color=LINE_COLOR, linewidth=1.2))
        axes.add_patch(plt.Rectangle((5.5, y - 0.35), 4.3, 0.7, facecolor='#e6f2ee', edgecolor='none'))
        axes.text(7.65, y, split, ha='center', va='center', fontsize=font)
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig2-split-design')
    plt.close(figure)
    return path


def draw_learning_curves(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 3: learning curves of an overfitted and an underfitted model.

    Returns the path of the saved figure.
    """
    figure = _match_fig1_text(build=_build_learning_curves, width=CURVES_FIGSIZE[0])
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig3-learning-curves')
    plt.close(figure)
    return path


def _build_learning_curves(scale: float) -> plt.Figure:
    """Build the figure of Fig 3 with the fonts at the given scale, without saving it."""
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
    """Draw Fig 4: an input outside the training data by range, combination, and density.

    Returns the path of the saved figure.
    """
    figure = _match_fig1_text(build=_build_input_regions, width=REGIONS_FIGSIZE[0])
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig4-input-regions')
    plt.close(figure)
    return path


def _build_input_regions(scale: float) -> plt.Figure:
    """Build the figure of Fig 4 with the fonts at the given scale, without saving it."""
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
               plt.Line2D([], [], marker='o', linestyle='none', color=COLORS['new'], label='New input'),
               plt.Line2D([], [], linestyle='--', color=COLORS['frame'], label='Range of each predictor')]
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    figure.subplots_adjust(bottom=0.28, wspace=0.15)
    return figure


def parse_args() -> argparse.Namespace:
    """Read the output folder from the command line."""
    parser = argparse.ArgumentParser(
        prog=pathlib.Path(__file__).name,
        description=f"{pathlib.Path(__file__).name} {__version__}\n"
                    f"Draw Fig 1 to Fig 4 of model-validation-considerations-ko.md.",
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
                    draw_split_design(output_folder=arguments.output_folder),
                    draw_learning_curves(output_folder=arguments.output_folder),
                    draw_input_regions(output_folder=arguments.output_folder)):
        print(f"wrote {written}")
