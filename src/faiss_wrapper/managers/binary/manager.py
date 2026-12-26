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
from ...types import BinaryVectorArray, SearchResultArrays


@dataclass
class FaissBinaryManager(
    FaissManager[BinaryVectorArray, faiss.IndexBinary, np.int32], ABC
):
    """
    Faiss manager for binary search with Hamming distance.

    Vectors must be uint8 arrays of shape (n, d_bits // 8).

    Parameters
    ----------
    dimension: int
        Number of bits per vector (d_bits). Stored vectors have dimension // 8 bytes.
    metric: FaissMetric
        Must be FaissMetric.HAMMING (Hamming distance is always used).
    """

    @override
    def _validate_parameters(self) -> None:
        super()._validate_parameters()
        if self.dimension % 8 != 0:
            raise ValueError("dimension (d_bits) must be a multiple of 8.")

    @override
    def _add_to_index(self, vectors: BinaryVectorArray) -> None:
        # The Faiss stubs overload on torch.Tensor, which is unknown without torch installed.
        self.index.add(vectors)  # pyright: ignore[reportUnknownMemberType]

    @override
    def _search_index(
        self, vectors: BinaryVectorArray, k: int
    ) -> SearchResultArrays[np.int32]:
        # The Faiss stubs overload on torch.Tensor, which is unknown without torch installed.
        return cast(
            SearchResultArrays[np.int32],
            self.index.search(vectors, k),  # pyright: ignore[reportUnknownMemberType]
        )

    @override
    def add(self, vectors: BinaryVectorArray) -> None:
        """
        Add packed binary vectors to the index.

        Parameters
        ----------
        vectors : BinaryVectorArray
            Packed binary vectors (uint8), shape ``(n, dimension // 8)``.
        """
        super().add(vectors)

    @override
    def search_batch(
        self, vectors: BinaryVectorArray, k: int = 10
    ) -> FaissResults[np.int32]:
        """
        Search the index for nearest neighbors among a batch of binary query vectors.

        Parameters
        ----------
        vectors : BinaryVectorArray
            Packed binary query vectors (uint8), shape ``(n_query, dimension // 8)``.
        k : int, optional
            Number of nearest neighbors to return per query.

        Returns
        -------
        FaissResults[np.int32]
            Nearest neighbors for each query, shape ``(n_query, k)``.
        """
        return super().search_batch(vectors, k)

    @override
    def search_single(
        self, vector: BinaryVectorArray, k: int = 10
    ) -> FaissResult[np.int32]:
        """
        Search the index for nearest neighbors among a single binary query vector.

        Parameters
        ----------
        vector : BinaryVectorArray
            Packed binary query vector (uint8), shape ``(dimension // 8,)``.
        k : int, optional
            Number of nearest neighbors to return.

        Returns
        -------
        FaissResult[np.int32]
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
        return FaissDType.BINARY

    @property
    @override
    def save_function(self) -> Callable[[faiss.IndexBinary, str], None]:
        """
        Returns the save function for the binary index.

        Returns
        -------
        Callable[[faiss.IndexBinary, str], None]: The save function for the binary index.
        """
        return faiss.write_index_binary

    @property
    @override
    def load_function(self) -> Callable[[str], faiss.IndexBinary]:
        """
        Returns the load function for the binary index.

        Returns
        -------
        Callable[[str], faiss.IndexBinary]: The load function for the binary index.
        """
        return faiss.read_index_binary
