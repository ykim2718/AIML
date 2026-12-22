# Feature-Engineering/Feature-Space-Representation/src/arrangement_concepts.py
"""Draw the concept figures of DeepInsight, REFINED and IGTD as SVG files.

Each figure is an 8 x 8 image whose colors mark groups of similar features. The marks on top show
what the algorithm works on: overlapped pixels, preserved distances, or a pixel swap.
"""

import argparse
import pathlib
import sys
from typing import Final, Literal, TypeAlias, get_args

__author__ = 'yRocket'
__version__ = "0.0.1+20261222"  # Semantic Versioning: Major.Minor.Patch+YYYYMMDD
__all__ = ['ArrangementConcept']


class ArrangementConcept:
    """Render the concept figure of one arrangement algorithm."""

    Algorithm: TypeAlias = Literal['deepinsight', 'refined', 'igtd']
    ALGORITHMS: Final[tuple[Algorithm, ...]] = get_args(Algorithm)

    CELL: Final[int] = 32  # pitch of one image pixel, in SVG units
    GAP: Final[int] = 4  # space between two image pixels
    MARGIN: Final[int] = 16
    BACKGROUND: Final[str] = '#000000'
    MARK: Final[str] = '#ededed'

    FILE_NAMES: Final[dict[Algorithm, str]] = {
        'deepinsight': 'fig4.svg', 'refined': 'fig5.svg', 'igtd': 'fig6.svg'}
    # Letter = feature group (B blue, G green, O orange, X overlap), digit = shade within the group.
    PALETTE: Final[dict[str, str]] = {
        'B0': '#375282', 'B1': '#4567a4', 'B2': '#537cc5', 'B3': '#6191e6',
        'G0': '#386050', 'G1': '#467864', 'G2': '#549078', 'G3': '#62a98d',
        'O0': '#8a622f', 'O1': '#9f7036', 'O2': '#bf8741', 'O3': '#df9e4c',
        'X0': '#727579', 'X1': '#adb1b7', 'X2': '#cacfd5'}
    GRIDS: Final[dict[Algorithm, tuple[str, ...]]] = {
        'deepinsight': (
            'B0 B1 B2 B3 B0 B1 O2 O3',
            'B0 B1 B2 B3 B0 O1 O2 O3',
            'B0 B1 B2 B3 X0 O1 O2 O3',
            'B0 B1 B2 X2 X0 O1 O2 O3',
            'B0 B1 X1 X2 X0 O1 O2 O3',
            'B0 G1 G2 G3 G0 G1 G2 G3',
            'G0 G1 G2 G3 G0 G1 G2 G3',
            'G0 G1 G2 G3 G0 G1 G2 G3'),
        'refined': (
            'B0 B1 B2 B3 G0 G1 G2 O3',
            'B0 B1 B2 B3 G0 G1 G2 O3',
            'B0 B1 B2 G3 G0 G1 G2 O3',
            'B0 B1 B2 G3 G0 G1 O2 O3',
            'B0 B1 G2 G3 G0 G1 O2 O3',
            'B0 B1 G2 G3 G0 O1 O2 O3',
            'B0 B1 G2 G3 G0 O1 O2 O3',
            'B0 G1 G2 G3 G0 O1 O2 O3'),
        'igtd': (
            'B0 B1 B3 B0 B1 G3 G0 G2',
            'B3 B0 B1 B3 G0 G2 G3 G0',
            'B1 B3 B0 G2 G3 G0 G2 G3',
            'B0 B1 G3 G0 G2 G3 G0 O2',
            'B3 G0 G2 G3 G0 G2 O3 O0',
            'G2 G3 G0 G2 G3 O0 O2 O3',
            'G0 G2 G3 G0 O2 O3 O0 O2',
            'G3 G0 G2 O3 O0 O2 O3 O0')}
    DISTANCE_POINTS: Final[tuple[tuple[int, int], ...]] = ((1, 1), (3, 4), (6, 6))  # (row, column)
    SWAP_PIXELS: Final[tuple[tuple[int, int], ...]] = ((1, 1), (4, 6))  # (row, column)

    def __init__(self, algorithm: Algorithm, output_folder: pathlib.Path) -> None:
        if algorithm not in self.ALGORITHMS:
            raise ValueError(f"{algorithm!r} not in {self.ALGORITHMS}")
        self.algorithm = algorithm
        self.output_folder = output_folder

    def draw(self) -> pathlib.Path:
        """Write the figure into `output_folder` and return its path."""
        marks = {'deepinsight': self._no_marks, 'refined': self._distance_marks, 'igtd': self._swap_marks}
        size = 2 * self.MARGIN + 8 * self.CELL - self.GAP
        svg = '\n'.join([
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">',
            f'<rect width="{size}" height="{size}" fill="{self.BACKGROUND}"/>',
            *self._pixels(), *marks[self.algorithm](), '</svg>', ''])
        path = self.output_folder / self.FILE_NAMES[self.algorithm]
        self.output_folder.mkdir(parents=True, exist_ok=True)
        path.write_text(svg, encoding='utf-8')
        return path

    def _pixels(self) -> list[str]:
        side = self.CELL - self.GAP
        corners: dict[str, list[str]] = {}
        for row, line in enumerate(self.GRIDS[self.algorithm]):
            for column, code in enumerate(line.split()):
                corner = f'M{self.MARGIN + column * self.CELL} {self.MARGIN + row * self.CELL}h{side}v{side}h-{side}z'
                corners.setdefault(code, []).append(corner)
        return [f'<path fill="{self.PALETTE[code]}" d="{"".join(d)}"/>' for code, d in corners.items()]

    def _center(self, pixel: tuple[int, int]) -> tuple[int, int]:
        offset = self.MARGIN + (self.CELL - self.GAP) // 2
        return offset + pixel[1] * self.CELL, offset + pixel[0] * self.CELL

    def _dashed(self, d: str) -> str:
        return f'<path d="{d}" fill="none" stroke="{self.MARK}" stroke-width="3" stroke-dasharray="8 6"/>'

    def _no_marks(self) -> list[str]:
        return []

    def _distance_marks(self) -> list[str]:
        centers = [self._center(pixel=pixel) for pixel in self.DISTANCE_POINTS]
        line = 'M' + 'L'.join(f'{x} {y}' for x, y in centers)
        return [self._dashed(d=line), *(f'<circle cx="{x}" cy="{y}" r="9" fill="{self.MARK}"/>' for x, y in centers)]

    def _swap_marks(self) -> list[str]:
        (x0, y0), (x1, y1) = (self._center(pixel=pixel) for pixel in self.SWAP_PIXELS)
        dx = x1 - x0
        half = self.CELL // 2 - 1
        curves = [f'M{x0} {y0}C{x0 + dx * 0.55:g} {y0 - 26} {x1 - 8} {y0 + 2} {x1} {y1}',
                  f'M{x1} {y1}C{x1 - dx * 0.5:g} {y1 + 62} {x0 + 10} {y1 + 50} {x0} {y0}']
        frames = [f'<rect x="{x - half}" y="{y - half}" width="{2 * half}" height="{2 * half}" fill="none" '
                  f'stroke="{self.MARK}" stroke-width="4"/>' for x, y in ((x0, y0), (x1, y1))]
        return [*(self._dashed(d=curve) for curve in curves), *frames]


def parse_args() -> argparse.Namespace:
    script = pathlib.Path(__file__).name
    parser = argparse.ArgumentParser(
        prog=script, usage=f'{script} {__version__}\n       {script} --output-folder <FOLDER>',
        description='Draw the concept figures of DeepInsight, REFINED and IGTD.')
    parser.add_argument('-v', '--version', action='version', version=__version__)
    parser.add_argument('--output-folder', type=pathlib.Path, required=True, help='folder that receives the SVG files')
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
    for name in ArrangementConcept.ALGORITHMS:
        print(ArrangementConcept(algorithm=name, output_folder=cli.output_folder).draw())
