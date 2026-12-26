from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from array_type import IntegerArray
from numpy.typing import NDArray
from parameter_validator import ParameterValidator

from ..types import ValueDType
from .neighbor_sorter import NeighborSorter


@dataclass
class SearchResult[ValueT: ValueDType]:
    """
    Search result for a single query vector.

    Neighbors are sorted nearest-first on construction: ascending by value for
    distance metrics, descending for similarity metrics such as inner product.

    Attributes
    ----------
    values : NDArray[ValueT]
        The values of the nearest neighbors - distances for distance metrics,
        similarities for similarity metrics. Shape ``(k,)``; a ``(1, k)`` row
        is flattened.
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
        Flatten a single row, validate the arrays, and sort neighbors nearest-first.

        Raises
        ------
        ValueError
            If the shapes differ, or the arrays are neither 1-D nor a single row.
        """
        ParameterValidator.require_booleans(is_larger_nearer=self.is_larger_nearer)
        if self.values.shape != self.indices.shape:
            raise ValueError(
                f"values and indices must have the same shape. Got {self.values.shape} and {self.indices.shape}."
            )
        if self.values.ndim == 2 and self.values.shape[0] == 1:
            self.values = self.values.reshape(-1)
            self.indices = self.indices.reshape(-1)
        elif self.values.ndim != 1:
            raise ValueError(
                f"values and indices must be 1-D or a single row with shape (1, k). Got shape={self.values.shape}."
            )
        order: IntegerArray = NeighborSorter.order_of(
            self.values, is_larger_nearer=self.is_larger_nearer
        )
        self.values = self.values[order]
        self.indices = self.indices[order]

    def __len__(self) -> int:
        """
        Return the number of neighbors.

        Returns
        -------
        int
            Neighbor count (``k``).
        """
        return len(self.values)

    @property
    def neighbor_count(self) -> int:
        """
        Return the number of neighbors.

        Returns
        -------
        int
            Neighbor count (``k``).
        """
        return len(self.values)

    @property
    def nearest_neighbor(self) -> SearchResult[ValueT]:
        """
        Return the nearest neighbor.

        Returns
        -------
        SearchResult[ValueT]
            Value and index with shape ``(1,)``.
        """
        return SearchResult(
            values=self.values[:1],
            indices=self.indices[:1],
            is_larger_nearer=self.is_larger_nearer,
        )

    @property
    def nearest_value(self) -> float:
        """
        Return the value of the nearest neighbor.

        Returns
        -------
        float
            The nearest neighbor's value.
        """
        return self.values.item(0)

    @property
    def nearest_index(self) -> int:
        """
        Return the index of the nearest neighbor.

        Returns
        -------
        int
            The nearest neighbor's index.
        """
        return self.indices.item(0)

    def top_k_neighbors(self, k: int) -> SearchResult[ValueT]:
        """
        Return the first ``k`` neighbors from the sorted result.

        Parameters
        ----------
        k : int
            The number of neighbors to return.

        Returns
        -------
        SearchResult[ValueT]
            Values and indices with shape ``(k,)``.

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
        return SearchResult(
            values=self.values[:k],
            indices=self.indices[:k],
            is_larger_nearer=self.is_larger_nearer,
        )

    def filter_by_value(self, value: float) -> SearchResult[ValueT]:
        """
        Keep the neighbors that are at least as near as ``value``.

        Parameters
        ----------
        value : float
            Threshold to keep: neighbors with a value at least as near as
            this are kept (``>= value`` when a larger value is nearer,
            ``<= value`` otherwise).

        Returns
        -------
        SearchResult[ValueT]
            Filtered values and indices with shape ``(n,)``, where ``n <= k``.
            A warning is issued when no neighbor is kept.
        """
        ParameterValidator.require_real_numbers(value=value)
        mask: NDArray[np.bool_] = (
            self.values >= value if self.is_larger_nearer else self.values <= value
        )
        if not mask.any():
            warnings.warn(
                "No neighbors found within the value threshold.", stacklevel=2
            )
        return SearchResult(
            values=self.values[mask],
            indices=self.indices[mask],
            is_larger_nearer=self.is_larger_nearer,
        )
