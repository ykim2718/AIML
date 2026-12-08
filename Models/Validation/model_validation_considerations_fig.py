"""Draw the figures of model-validation-considerations-ko.md.

Fig 1 shows how the distributions, the data sets and their average losses are related, and the gaps between them.
Fig 2 shows the eight categories of the considerations under the train-to-test gap and the test-to-deploy gap,
in the order of the model development flow, and the items under each.
Fig 3 shows schematic learning curves of an overfitted and an underfitted model.
Fig 4 shows the validation losses of repeated runs and their mean.
Fig 5 shows the deploy data split into row groups, each with its average loss and its share of the rows.
Fig 6 shows the three cases of a row outside the training data: range, combination, and density.
Each figure is saved as svg or png, whichever file is smaller, and the other format is removed.
The largest text of Fig 2, its category headings, is shown at the body text size of the document,
and the margin of Fig 2 on each of its four sides equals that text size.
The fonts of the other figures are scaled so that, shown at the same width as Fig 2, their text has the size Fig 2 text has before that reduction.

Changelog:
    0.2.0: removed the split design figure; its content moved to Table 3 of the document.
    0.3.0: Fig 1 is cut at its drawn pixels, with a margin on all four sides equal to its largest text size.
    0.4.0: Fig 3 groups the categories under the train-to-test gap and the test-to-deploy gap.
    0.5.0: added the data and loss relationship, repeated loss and row group loss figures; figures renumbered 1 to 6.
"""
__author__ = 'yRocket'
__version__ = "0.5.1+20261208"  # Semantic Versioning: Major.Minor.Patch+YYYYMMDD

import argparse
import pathlib
import sys
from typing import Union

import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.transforms
import numpy as np
from scipy.spatial import ConvexHull

__all__ = ['draw_data_loss_relation', 'draw_category_tree', 'draw_learning_curves', 'draw_repeated_loss',
           'draw_group_loss', 'draw_input_regions', 'save_smaller']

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
TREE_SHOWN_WIDTH_PX: float = 700.0  # width attribute of the Fig 2 <img> in the document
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
INK_DPI: float = 300.0  # resolution at which the drawn pixels of Fig 2 are found
INK_WHITE_LEVEL: int = 250  # a channel below this value counts as drawn


def _apply_fonts(scale: float) -> float:
    """Set the font sizes to FONT_SIZES times the scale and return the scale."""
    plt.rcParams.update({'font.size': FONT_SIZES['text'] * scale,
                         'axes.labelsize': FONT_SIZES['axis_label'] * scale,
                         'svg.fonttype': 'path'})
    return scale


def draw_category_tree(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 2: the eight categories as boxes under their two gaps, with their items listed under each.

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
        raise RuntimeError(f"the largest text of Fig 2 did not reach {BODY_FONT_PX} px: {factor=}")
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig2-categories', bbox_inches=box)
    plt.close(figure)
    return path


def _build_category_tree(text_factor: float = 1.0) -> plt.Figure:
    """Build the figure of Fig 2 without saving it.

    text_factor multiplies every text size of Fig 2; the layout and the line widths stay the same.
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
    """Build a figure whose text, shown at the width of Fig 2, has the size of the Fig 2 text.

    A figure saved with bbox_inches='tight' is cropped, and the document shows every figure at one width.
    The shown text size is then the font size over the saved width, so the scale is corrected until the
    saved width of the figure, divided by its scale, equals that of Fig 2.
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
    raise RuntimeError(f"the text size did not match Fig 2 in {FONT_MATCH_ROUNDS} rounds: {factor=}")


def draw_learning_curves(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 3: learning curves of an overfitted and an underfitted model.

    Returns the path of the saved figure.
    """
    figure = _match_tree_text(build=_build_learning_curves, width=CURVES_FIGSIZE[0])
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
    """Draw Fig 6: a row outside the training data by range, combination, and density.

    Returns the path of the saved figure.
    """
    figure = _match_tree_text(build=_build_input_regions, width=REGIONS_FIGSIZE[0])
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig6-input-regions')
    plt.close(figure)
    return path


def _build_input_regions(scale: float) -> plt.Figure:
    """Build the figure of Fig 6 with the fonts at the given scale, without saving it."""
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


RELATION_FIGSIZE: tuple = (10.0, 10.8)
REPEATED_FIGSIZE: tuple = (10.0, 5.4)
GROUP_FIGSIZE: tuple = (10.0, 5.0)
DEVELOP_COLOR: str = TABLEAU['tab:blue']
DEPLOY_COLOR: str = TABLEAU['tab:green']
SHIFT_COLOR: str = TABLEAU['tab:orange']
REPEATED_LOSSES: tuple = (0.70, 0.52, 0.83, 0.58, 0.75)  # schematic L_{S_valid, r}, r = 1 .. 5
GROUP_ROWS: tuple = (3, 4, 2)  # rows drawn in each row group
GROUP_COLORS: tuple = (TABLEAU['tab:blue'], TABLEAU['tab:green'], TABLEAU['tab:orange'])


def _box(axes: plt.Axes, centre: tuple, size: tuple, color: str, text: str, fontsize: float,
         linestyle: str = '-', face: str = 'white', weight: str = 'normal') -> None:
    """Draw a rounded box of the given centre and size with its text in the middle."""
    (x, y), (width, height) = centre, size
    axes.add_patch(matplotlib.patches.FancyBboxPatch(
        (x - width / 2.0, y - height / 2.0), width, height, boxstyle='round,pad=0,rounding_size=0.15',
        facecolor=face, edgecolor=color, linewidth=1.8, linestyle=linestyle))
    if text:
        axes.text(x, y, text, ha='center', va='center', fontsize=fontsize, fontweight=weight)


def _arrow(axes: plt.Axes, start: tuple, end: tuple, color: str = LINE_COLOR) -> None:
    """Draw an arrow from start to end."""
    axes.annotate('', xy=end, xytext=start,
                  arrowprops={'arrowstyle': '-|>', 'color': color, 'linewidth': 1.6, 'mutation_scale': 16})


def _bracket(axes: plt.Axes, xs: tuple, top: float, bottom: float, color: str = LINE_COLOR) -> None:
    """Draw a bracket whose ticks hang from top at each x down to bottom, joined at bottom."""
    for x in xs:
        axes.plot([x, x], [top, bottom], color=color, linewidth=1.6)
    axes.plot([min(xs), max(xs)], [bottom, bottom], color=color, linewidth=1.6)


def draw_data_loss_relation(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 1: the distributions, the data sampled from them, their average losses and the gaps.

    Returns the path of the saved figure.
    """
    figure = _match_tree_text(build=_build_data_loss_relation, width=RELATION_FIGSIZE[0])
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig1-data-loss-relation')
    plt.close(figure)
    return path


def _build_data_loss_relation(scale: float) -> plt.Figure:
    """Build the figure of Fig 1 with the fonts at the given scale, without saving it."""
    _apply_fonts(scale=scale)
    size = FONT_SIZES['axis_label'] * scale
    figure, axes = plt.subplots(figsize=RELATION_FIGSIZE)
    axes.set_xlim(0.0, 12.0)
    axes.set_ylim(0.0, 13.0)
    axes.axis('off')
    _box(axes, (4.05, 6.7), (7.7, 12.4), DEVELOP_COLOR, '', size, linestyle='--')
    _box(axes, (10.05, 6.7), (3.7, 12.4), DEPLOY_COLOR, '', size, linestyle='--')
    axes.text(4.05, 12.3, 'Development', ha='center', va='center', fontsize=size * 1.2, fontweight='bold')
    axes.text(10.05, 12.3, 'Deployment', ha='center', va='center', fontsize=size * 1.2, fontweight='bold')
    for x, color, name in ((4.05, DEVELOP_COLOR, '$D$'), (10.05, DEPLOY_COLOR, "$D'$")):
        axes.add_patch(matplotlib.patches.Ellipse((x, 10.8), 2.9, 1.7, facecolor='white', edgecolor=color,
                                                  linewidth=1.8))
        axes.text(x, 11.05, name, ha='center', va='center', fontsize=size * 1.5)
        axes.text(x, 10.45, 'Distribution', ha='center', va='center', fontsize=size)
    _arrow(axes, (5.5, 10.8), (8.6, 10.8), color=SHIFT_COLOR)
    axes.text(6.9, 10.95, 'Distribution\nShift', ha='center', va='bottom', fontsize=size, color=SHIFT_COLOR)
    columns = ((1.5, DEVELOP_COLOR, 'Training', r'$S_{\mathrm{train}}$', r'$L_{\mathrm{train}}$'),
               (4.05, DEVELOP_COLOR, 'Validation', r'$S_{\mathrm{valid}}$',
                r'$L_{S_{\mathrm{valid}}}^{(k)}(\mathrm{model})$'),
               (6.6, DEVELOP_COLOR, 'Test', r'$S_{\mathrm{test}}$', r'$L_{\mathrm{test}}$'),
               (10.05, DEPLOY_COLOR, 'Deploy', "$S'$", r'$L_{\mathrm{deploy}}$'))
    axes.plot([4.05, 4.05], [9.95, 9.3], color=LINE_COLOR, linewidth=1.6)
    axes.plot([1.5, 6.6], [9.3, 9.3], color=LINE_COLOR, linewidth=1.6)
    for x in (1.5, 4.05, 6.6):
        axes.plot([x, x], [9.3, 8.75], color=LINE_COLOR, linewidth=1.6)
    axes.plot([10.05, 10.05], [9.95, 8.75], color=LINE_COLOR, linewidth=1.6)
    axes.text(4.05, 9.55, 'Sampling', ha='center', va='bottom', fontsize=size,
              bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.0})
    axes.text(10.05, 9.35, 'Sampling', ha='center', va='center', fontsize=size,
              bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.0})
    for x, color, name, data, loss in columns:
        _box(axes, (x, 7.65), (2.3, 2.2), color, '', size)
        axes.text(x, 8.3, name, ha='center', va='center', fontsize=size, fontweight='bold')
        axes.text(x, 7.75, data, ha='center', va='center', fontsize=size)
        axes.add_patch(plt.Rectangle((x - 0.8, 6.8), 1.6, 0.5, facecolor='white', edgecolor=LINE_COLOR,
                                     linewidth=1.0))
        axes.plot([x + 0.3, x + 0.3], [6.8, 7.3], color=LINE_COLOR, linewidth=1.0)
        axes.text(x - 0.25, 7.05, '$X$', ha='center', va='center', fontsize=size * 0.8)
        axes.text(x + 0.55, 7.05, '$Y$', ha='center', va='center', fontsize=size * 0.8)
        _arrow(axes, (x, 6.55), (x, 5.45))
        _box(axes, (x, 4.95), (2.3, 0.9), color, loss, size * (0.8 if x == 4.05 else 1.0))
    axes.text(4.05, 6.0, 'Loss evaluation', ha='center', va='center', fontsize=size,
              bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.0})
    _bracket(axes, (1.5, 6.45), top=4.35, bottom=3.9, color=DEVELOP_COLOR)
    _bracket(axes, (6.75, 10.05), top=4.35, bottom=3.9, color=DEPLOY_COLOR)
    axes.text(3.975, 3.35, r'TTG $= \sum_{k} G_k$', ha='center', va='center', fontsize=size, color=DEVELOP_COLOR)
    axes.text(9.15, 3.35, r'TDG $= \sum_{k} H_k$', ha='center', va='center', fontsize=size, color=DEPLOY_COLOR)
    _bracket(axes, (1.5, 10.05), top=2.7, bottom=2.2)
    axes.text(5.8, 1.4, r'$\Delta L$ = TTG + TDG', ha='center', va='center', fontsize=size * 1.2,
              fontweight='bold')
    return figure


def draw_repeated_loss(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 4: the validation losses of repeated runs and their mean.

    Returns the path of the saved figure.
    """
    figure = _match_tree_text(build=_build_repeated_loss, width=REPEATED_FIGSIZE[0])
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig4-repeated-loss')
    plt.close(figure)
    return path


def _build_repeated_loss(scale: float) -> plt.Figure:
    """Build the figure of Fig 4 with the fonts at the given scale, without saving it."""
    _apply_fonts(scale=scale)
    size = FONT_SIZES['axis_label'] * scale
    figure, axes = plt.subplots(figsize=REPEATED_FIGSIZE)
    repeats = np.arange(1, len(REPEATED_LOSSES) + 1)
    mean = float(np.mean(REPEATED_LOSSES))
    axes.bar(repeats, REPEATED_LOSSES, width=0.55, color=DEVELOP_COLOR, alpha=0.75)
    axes.axhline(mean, color=SHIFT_COLOR, linestyle='--', linewidth=2.2)
    axes.text(len(repeats) + 1.15, mean + 0.03, 'Mean', ha='right', va='bottom', fontsize=size, color=SHIFT_COLOR)
    axes.set_xticks(repeats)
    axes.set_xticklabels([f'$r = {r}$' for r in repeats], fontsize=size)
    axes.set_yticks([])
    axes.set_ylim(0.0, 1.0)
    axes.set_xlim(0.4, len(repeats) + 1.3)
    axes.set_ylabel(r'$L_{S_{\mathrm{valid}},r}$', fontsize=size)
    for side in ('top', 'right'):
        axes.spines[side].set_visible(False)
    axes.text(0.5, -0.22, r'$L_{S_{\mathrm{valid}}}^{(3)}(\mathrm{model}) = \dfrac{1}{R}\sum_{r=1}^{R}'
              r' L_{S_{\mathrm{valid}},r}$', transform=axes.transAxes, ha='center', va='top', fontsize=size * 1.1)
    figure.subplots_adjust(bottom=0.32)
    return figure


def draw_group_loss(output_folder: pathlib.Path) -> pathlib.Path:
    """Draw Fig 5: the deploy data split into row groups with their average losses and shares of the rows.

    Returns the path of the saved figure.
    """
    figure = _match_tree_text(build=_build_group_loss, width=GROUP_FIGSIZE[0])
    path = save_smaller(figure=figure, output_folder=output_folder, stem='fig5-group-loss')
    plt.close(figure)
    return path


def _build_group_loss(scale: float) -> plt.Figure:
    """Build the figure of Fig 5 with the fonts at the given scale, without saving it."""
    if len(GROUP_COLORS) < len(GROUP_ROWS):
        raise ValueError(f"{len(GROUP_ROWS)} row groups but only {len(GROUP_COLORS)} colors.")
    _apply_fonts(scale=scale)
    size = FONT_SIZES['axis_label'] * scale
    figure, axes = plt.subplots(figsize=GROUP_FIGSIZE)
    axes.set_xlim(0.0, 12.0)
    axes.set_ylim(0.0, 6.0)
    axes.axis('off')
    row_width, gap, pad = 0.7, 0.2, 0.3
    x = 0.4
    for g, (rows, color) in enumerate(zip(GROUP_ROWS, GROUP_COLORS), start=1):
        width = rows * row_width + (rows - 1) * gap + 2 * pad
        _box(axes, (x + width / 2.0, 4.6), (width, 1.9), color, '', size)
        for index in range(rows):
            left = x + pad + index * (row_width + gap)
            axes.add_patch(matplotlib.patches.FancyBboxPatch(
                (left, 3.95), row_width, 1.3, boxstyle='round,pad=0,rounding_size=0.08',
                facecolor=color, edgecolor='none', alpha=0.35))
        axes.text(x + width / 2.0, 3.2, f'$g = {g}$', ha='center', va='center', fontsize=size)
        axes.text(x + width / 2.0, 2.55, f"$L_{{S',{g}}}$, $w_{g}$", ha='center', va='center', fontsize=size)
        x += width + 0.6
    axes.text(x - 0.1, 4.6, r'$\cdots$  $g = M$', ha='left', va='center', fontsize=size)
    axes.text(6.0, 1.1, r"$L_{S'} = \sum_{g=1}^{M} w_g L_{S',g}$", ha='center', va='center', fontsize=size * 1.1)
    return figure


def parse_args() -> argparse.Namespace:
    """Read the output folder from the command line."""
    parser = argparse.ArgumentParser(
        prog=pathlib.Path(__file__).name,
        description=f"{pathlib.Path(__file__).name} {__version__}\n"
                    f"Draw Fig 1 to Fig 6 of model-validation-considerations-ko.md.",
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
    for written in (draw_data_loss_relation(output_folder=arguments.output_folder),
                    draw_category_tree(output_folder=arguments.output_folder),
                    draw_learning_curves(output_folder=arguments.output_folder),
                    draw_repeated_loss(output_folder=arguments.output_folder),
                    draw_group_loss(output_folder=arguments.output_folder),
                    draw_input_regions(output_folder=arguments.output_folder)):
        print(f"wrote {written}")
