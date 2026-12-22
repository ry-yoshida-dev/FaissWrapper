"""Batch Faiss search results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IntegerArray

from ..types import SearchResultArrays
from .single import FaissResult
from .utils import NeighborSorter


@dataclass
class FaissResults:
    """
    Search results for one or more query vectors.

    Neighbors are sorted nearest-first in ``__post_init__`` so that the
    nearest neighbor appears at the front of each result row (see
    ``FaissMetric.is_larger_nearer``).

    Parameters
    ----------
    values : FloatArray
        The values of the nearest neighbors. Shape ``(n_queries, k)``.
    indices : IntegerArray
        The indices of the nearest neighbors. Shape ``(n_queries, k)``.
    is_larger_nearer : bool
        Whether a larger value means a nearer neighbor.
    """

    values: FloatArray
    indices: IntegerArray
    is_larger_nearer: bool

    def __post_init__(self) -> None:
        """
        Normalize to 2-D, validate arrays, and sort neighbors nearest-first.
        """
        self.values, self.indices = self._normalize_to_batch(
            self.values,
            self.indices,
        )
        sorted_values, sorted_indices = NeighborSorter.sort_batch(
            self.values,
            self.indices,
            is_larger_nearer=self.is_larger_nearer,
        )
        self.values = sorted_values
        self.indices = sorted_indices

    @staticmethod
    def _normalize_to_batch(
        values: FloatArray,
        indices: IntegerArray,
    ) -> SearchResultArrays:
        """
        Ensure values and indices are 2-D batch arrays.

        Parameters
        ----------
        values : FloatArray
            Neighbor values with shape ``(k,)`` or ``(n_queries, k)``.
        indices : IntegerArray
            Neighbor indices aligned with ``values``.

        Returns
        -------
        SearchResultArrays
            Batch arrays with shape ``(n_queries, k)``.

        Raises
        ------
        ValueError
            If shapes do not match or ndim is invalid.
        """
        if values.shape != indices.shape:
            raise ValueError(
                f"values and indices must have the same shape. Got {values.shape} and {indices.shape}."
            )
        if values.ndim == 1:
            return values.reshape(1, -1), indices.reshape(1, -1)
        if values.ndim == 2:
            return values, indices
        raise ValueError(
            f"values and indices must be 1-D or 2-D. Got ndim={values.ndim}."
        )

    def __len__(self) -> int:
        """
        Return the number of queries.

        Returns
        -------
        int
            Query count.
        """
        return len(self.values)

    @property
    def neighbor_count(self) -> int:
        """
        Return the number of neighbors per query.

        Returns
        -------
        int
            Neighbor count (``k``).
        """
        return np.size(self.values, 1)

    @property
    def nearest_neighbors(self) -> FaissResults:
        """
        Return the nearest neighbor for each query.

        Returns
        -------
        FaissResults
            Values and indices with shape ``(n_queries, 1)``.
        """
        return FaissResults(
            values=self.values[:, :1],
            indices=self.indices[:, :1],
            is_larger_nearer=self.is_larger_nearer,
        )

    @property
    def nearest_values(self) -> FloatArray:
        """
        Return the nearest neighbor's value for each query.

        Returns
        -------
        FloatArray
            Per-query nearest values. Shape ``(n_queries,)``.
        """
        return self.values[:, 0]

    def top_k_neighbors(self, k: int) -> SearchResultArrays:
        """
        Return the first ``k`` neighbors from the sorted result.

        Parameters
        ----------
        k : int
            The number of neighbors to return.

        Returns
        -------
        SearchResultArrays
            Values and indices with shape ``(n_queries, k)``.

        Raises
        ------
        ValueError
            If ``k`` is not in ``(0, neighbor_count]``.
        """
        if k <= 0:
            raise ValueError("k must be greater than 0.")
        neighbor_count: int = self.neighbor_count
        if k > neighbor_count:
            raise ValueError(
                f"k must be less than or equal to the number of neighbors. Got {k} and {neighbor_count}."
            )
        return self.values[:, :k], self.indices[:, :k]

    def __getitem__(self, index: int) -> FaissResult:
        """
        Return the search result for a single query row.

        Parameters
        ----------
        index : int
            Zero-based query index.

        Returns
        -------
        FaissResult
            Values and indices with shape ``(k,)``.
        """
        # List indexing keeps the row as a typed (1, k) array; FaissResult flattens it.
        return FaissResult(
            values=self.values[[index]],
            indices=self.indices[[index]],
            is_larger_nearer=self.is_larger_nearer,
        )

    @classmethod
    def from_result(cls, result: FaissResult) -> FaissResults:
        """
        Wrap a single-query result as a batch of size one.

        Parameters
        ----------
        result : FaissResult
            Single-query search result.

        Returns
        -------
        FaissResults
            Batch result with shape ``(1, k)``.
        """
        return cls(
            values=result.values.reshape(1, -1),
            indices=result.indices.reshape(1, -1),
            is_larger_nearer=result.is_larger_nearer,
        )
