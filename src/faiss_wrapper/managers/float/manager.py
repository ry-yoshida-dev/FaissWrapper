from __future__ import annotations

from abc import ABC
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast, override

import faiss
import numpy as np

from ...dtype import FaissDType
from ...manager import FaissManager
from ...result import FaissResult, FaissResults
from ...types import FloatVectorArray, SearchResultArrays


@dataclass
class FaissFloatManager(FaissManager[FloatVectorArray, faiss.Index, np.float32], ABC):
    """
    Faiss manager for float search.

    Parameters
    ----------
    dimension: int
        The dimension of the vectors.
    metric: FaissMetric
        The metric to use.
    """

    @override
    def _validate_parameters(self) -> None:
        """
        Validate the parameters of the manager.
        """
        super()._validate_parameters()

    @override
    def _add_to_index(self, vectors: FloatVectorArray) -> None:
        # The Faiss stubs overload on torch.Tensor, which is unknown without torch installed.
        self.index.add(vectors)  # pyright: ignore[reportUnknownMemberType]

    @override
    def _search_index(
        self, vectors: FloatVectorArray, k: int
    ) -> SearchResultArrays[np.float32]:
        # The Faiss stubs overload on torch.Tensor, which is unknown without torch installed.
        return cast(
            SearchResultArrays[np.float32],
            self.index.search(vectors, k),  # pyright: ignore[reportUnknownMemberType]
        )

    @override
    def add(self, vectors: FloatVectorArray) -> None:
        """
        Add float vectors to the index.

        Parameters
        ----------
        vectors : FloatVectorArray
            Float vectors to add, shape ``(n, dimension)``.
        """
        super().add(vectors)

    @override
    def search_batch(
        self, vectors: FloatVectorArray, k: int = 10
    ) -> FaissResults[np.float32]:
        """
        Search the index for nearest neighbors among a batch of float query vectors.

        Parameters
        ----------
        vectors : FloatVectorArray
            Query vectors, shape ``(n_query, dimension)``.
        k : int, optional
            Number of nearest neighbors to return per query.

        Returns
        -------
        FaissResults[np.float32]
            Nearest neighbors for each query, shape ``(n_query, k)``.
        """
        return super().search_batch(vectors, k)

    @override
    def search_single(
        self, vector: FloatVectorArray, k: int = 10
    ) -> FaissResult[np.float32]:
        """
        Search the index for nearest neighbors among a single float query vector.

        Parameters
        ----------
        vector : FloatVectorArray
            Query vector, shape ``(dimension,)``.
        k : int, optional
            Number of nearest neighbors to return.

        Returns
        -------
        FaissResult[np.float32]
            Nearest neighbors for the query, shape ``(k,)``.
        """
        return super().search_single(vector, k)

    @property
    @override
    def dtype(self) -> FaissDType:
        """
        Returns the data type of the vectors.

        Returns
        -------
        FaissDType: The data type of the vectors.
        """
        return FaissDType.FLOAT

    @property
    @override
    def save_function(self) -> Callable[[faiss.Index, str], None]:
        """
        Returns the save function for the float index.

        Returns
        -------
        Callable[[faiss.Index, str], None]: The save function for the float index.
        """
        return faiss.write_index

    @property
    @override
    def load_function(self) -> Callable[[str], faiss.Index]:
        """
        Returns the load function for the float index.

        Returns
        -------
        Callable[[str], faiss.Index]: The load function for the float index.
        """
        return faiss.read_index
