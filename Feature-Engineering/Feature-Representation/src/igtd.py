# Feature-Engineering/Feature-Representation/src/igtd.py
"""Image Generator for Tabular Data: arrange features on a pixel grid by matching distance ranks."""

from typing import Literal, Optional, TypeAlias

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

__author__ = 'yRocket'
__version__ = "0.0.1+20261222"  # Semantic Versioning: Major.Minor.Patch+YYYYMMDD
__all__ = ['IGTD', 'distance_rank_matrix']


def distance_rank_matrix(points: np.ndarray, metric: str) -> np.ndarray:
    """Return the symmetric matrix of pairwise distance ranks, with average ranks for ties and a zero diagonal."""
    distances = pdist(points, metric=metric)
    if not np.isfinite(distances).all():
        raise ValueError(f"{metric} distance is not finite; look for missing values or constant features")
    # Rounding keeps distances that are equal in exact arithmetic tied after floating-point error.
    return squareform(rankdata(np.round(distances, decimals=10), method='average'))


class IGTD:
    """Learn one feature arrangement on training data and apply it to any sample.

    `order_[k]` is the feature placed on pixel k, counted row by row.
    """

    ErrorType: TypeAlias = Literal['l1', 'l2']

    def __init__(self, height: int, width: int, feature_metric: str = 'euclidean', pixel_metric: str = 'euclidean',
                 error_type: ErrorType = 'l1', max_iterations: int = 30_000, patience: int = 500,
                 min_total_reduction: float = 1e-6, min_swap_reduction: float = 0.0,
                 initial_order: Optional[np.ndarray] = None) -> None:
        if error_type not in ('l1', 'l2'):
            raise ValueError(f"{error_type=} is neither 'l1' nor 'l2'")
        self.height, self.width = height, width
        self.feature_metric, self.pixel_metric = feature_metric, pixel_metric
        self.error_type = error_type
        self.max_iterations, self.patience = max_iterations, patience
        self.min_total_reduction, self.min_swap_reduction = min_total_reduction, min_swap_reduction
        self.initial_order = initial_order

    def fit(self, X: np.ndarray) -> 'IGTD':
        """Search the arrangement from the training matrix X of shape (samples, features)."""
        feature_count = X.shape[1]
        if feature_count != self.height * self.width:
            raise ValueError(f"{feature_count} features do not fill {self.height} x {self.width} pixels")
        self.R_ = distance_rank_matrix(points=X.T, metric=self.feature_metric)
        pixels = np.array([(row, column) for row in range(self.height) for column in range(self.width)])
        self.Q_ = distance_rank_matrix(points=pixels, metric=self.pixel_metric)
        order = np.arange(feature_count) if self.initial_order is None else np.array(self.initial_order)
        if sorted(order) != list(range(feature_count)):
            raise ValueError("initial_order is not a permutation of the features")
        last_considered = np.full(feature_count, -1)
        self.history_ = [self.rank_error(order=order)]
        self.order_, best_error = order.copy(), self.history_[0]
        for iteration in range(self.max_iterations):
            error = self.history_[-1]
            feature = int(np.argmin(last_considered))  # the feature left unconsidered for the longest time
            last_considered[feature] = iteration
            pixel = int(np.flatnonzero(order == feature)[0])
            changes = self._swap_changes(order=order, pixel=pixel)
            partner = int(np.argmin(changes))
            if error > 0 and -changes[partner] / error > self.min_swap_reduction:
                last_considered[order[partner]] = iteration  # both swapped features count as considered
                order[[pixel, partner]] = order[[partner, pixel]]
                error += changes[partner]
                if error < best_error:  # a negative min_swap_reduction lets the error rise again later
                    self.order_, best_error = order.copy(), error
            self.history_.append(float(error))
            if iteration + 1 >= self.patience:
                past = self.history_[-1 - self.patience]
                if past == 0 or (past - min(self.history_[-self.patience:])) / past < self.min_total_reduction:
                    break
        return self

    def rank_error(self, order: np.ndarray) -> float:
        """Return the rank error of one arrangement, summed over the feature pairs."""
        upper = np.triu_indices(len(order), k=1)
        return float(self._penalty(self.R_[np.ix_(order, order)] - self.Q_)[upper].sum())

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return images of shape (samples, height, width)."""
        return X[:, self.order_].reshape(-1, self.height, self.width)

    def inverse_transform(self, images: np.ndarray) -> np.ndarray:
        """Return the original matrix of shape (samples, features)."""
        return images.reshape(len(images), -1)[:, np.argsort(self.order_)]

    def _penalty(self, difference: np.ndarray) -> np.ndarray:
        return np.abs(difference) if self.error_type == 'l1' else difference ** 2

    def _swap_changes(self, order: np.ndarray, pixel: int) -> np.ndarray:
        """Return the error change of swapping `pixel` with every pixel; only the two moved rows are recomputed."""
        arranged = self.R_[np.ix_(order, order)]
        rows = np.arange(len(order))
        kept = self._penalty(arranged - self.Q_)
        partner_here = self._penalty(arranged - self.Q_[pixel])  # row b: the partner's feature moved onto `pixel`
        feature_there = self._penalty(arranged[pixel] - self.Q_)  # row b: the feature moved onto pixel b
        change = partner_here + feature_there - kept[pixel] - kept
        # The pair itself keeps its rank and its pixel distance, so its two columns do not count.
        change[:, pixel] = 0
        change[rows, rows] = 0
        result = change.sum(axis=1)
        result[pixel] = np.inf  # a feature is never swapped with itself
        return result
