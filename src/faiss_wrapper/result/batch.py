from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from array_type import IntegerArray
from numpy.typing import NDArray
from parameter_validator import ParameterValidator

from ..types import ValueDType
from .neighbor_sorter import NeighborSorter
from .single import SearchResult


@dataclass
class BatchSearchResult[ValueT: ValueDType]:
    """
    Search results for a batch of query vectors.

    Neighbors are sorted nearest-first within each query row on construction.

    Attributes
    ----------
    values : NDArray[ValueT]
        The values of the nearest neighbors. Shape ``(n_queries, k)``; a
        ``(k,)`` array is treated as a single query.
    indices : IntegerArray
        The indices of the nearest neighbors, aligned with ``values``. Faiss
        returns ``-1`` where fewer than ``k`` neighbors exist.
    is_larger_nearer : bool
        Whether a larger value means a nearer neighbor.
    """

    values: NDArray[ValueT]
    indices: IntegerArray
    is_larger_nearer: bool

    def __post_init__(self) -> None:
        """
        Expand a single row, validate the arrays, and sort neighbors nearest-first.

        Raises
        ------
        ValueError
            If the shapes differ, or the arrays are neither 1-D nor 2-D.
        """
        ParameterValidator.require_booleans(is_larger_nearer=self.is_larger_nearer)
        if self.values.shape != self.indices.shape:
            raise ValueError(
                f"values and indices must have the same shape. Got {self.values.shape} and {self.indices.shape}."
            )
        if self.values.ndim == 1:
            self.values = self.values.reshape(1, -1)
            self.indices = self.indices.reshape(1, -1)
        elif self.values.ndim != 2:
            raise ValueError(
                f"values and indices must be 1-D or 2-D. Got ndim={self.values.ndim}."
            )
        order: IntegerArray = NeighborSorter.order_of(
            self.values, is_larger_nearer=self.is_larger_nearer
        )
        self.values = np.take_along_axis(self.values, order, axis=1)
        self.indices = np.take_along_axis(self.indices, order, axis=1)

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
    def nearest_neighbors(self) -> BatchSearchResult[ValueT]:
        """
        Return the nearest neighbor of each query.

        Returns
        -------
        BatchSearchResult[ValueT]
            Values and indices with shape ``(n_queries, 1)``.
        """
        return self.top_k_neighbors(1)

    @property
    def nearest_values(self) -> NDArray[ValueT]:
        """
        Return the nearest neighbor's value for each query.

        Returns
        -------
        NDArray[ValueT]
            Per-query nearest values. Shape ``(n_queries,)``.
        """
        return self.values[:, 0]

    @property
    def nearest_indices(self) -> IntegerArray:
        """
        Return the nearest neighbor's index for each query.

        Returns
        -------
        IntegerArray
            Per-query nearest indices. Shape ``(n_queries,)``.
        """
        return self.indices[:, 0]

    def top_k_neighbors(self, k: int) -> BatchSearchResult[ValueT]:
        """
        Return the first ``k`` neighbors of each query from the sorted result.

        Parameters
        ----------
        k : int
            The number of neighbors to return.

        Returns
        -------
        BatchSearchResult[ValueT]
            Values and indices with shape ``(n_queries, k)``.

        Raises
        ------
        ValueError
            If ``k`` is not in ``(0, neighbor_count]``.
        """
        ParameterValidator.require_integers(k=k)
        if k <= 0:
            raise ValueError("k must be greater than 0.")
        neighbor_count: int = self.neighbor_count
        if k > neighbor_count:
            raise ValueError(
                f"k must be less than or equal to the number of neighbors. Got {k} and {neighbor_count}."
            )
        return BatchSearchResult(
            values=self.values[:, :k],
            indices=self.indices[:, :k],
            is_larger_nearer=self.is_larger_nearer,
        )

    def __getitem__(self, index: int) -> SearchResult[ValueT]:
        """
        Return the search result of a single query row.

        Parameters
        ----------
        index : int
            Zero-based query index; negative values count from the end.

        Returns
        -------
        SearchResult[ValueT]
            Values and indices with shape ``(k,)``.
        """
        # List indexing keeps the row as a typed (1, k) array; SearchResult flattens it.
        return SearchResult(
            values=self.values[[index]],
            indices=self.indices[[index]],
            is_larger_nearer=self.is_larger_nearer,
        )

    def __iter__(self) -> Iterator[SearchResult[ValueT]]:
        """
        Iterate over the search results of the queries, in query order.

        Returns
        -------
        Iterator[SearchResult[ValueT]]
            One result per query.
        """
        return (self[index] for index in range(len(self)))

    # Static, because a type checker cannot infer the type argument of an unspecialized ``cls``.
    @staticmethod
    def from_result[ResultValueT: ValueDType](
        result: SearchResult[ResultValueT],
    ) -> BatchSearchResult[ResultValueT]:
        """
        Wrap a single-query result as a batch of size one.

        Parameters
        ----------
        result : SearchResult[ResultValueT]
            Single-query search result.

        Returns
        -------
        BatchSearchResult[ResultValueT]
            Batch result with shape ``(1, k)``.
        """
        return BatchSearchResult(
            values=result.values.reshape(1, -1),
            indices=result.indices.reshape(1, -1),
            is_larger_nearer=result.is_larger_nearer,
        )
