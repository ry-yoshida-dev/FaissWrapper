from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import faiss
from array_type import IntegerArray
from numpy.typing import NDArray
from parameter_validator import ParameterValidator

from ..result import BatchSearchResult, SearchResult
from ..types import ValueDType, VectorArray


@dataclass
class Index[
    VectorArrayT: VectorArray,
    FaissIndexT: faiss.Index | faiss.IndexBinary,
    ValueT: ValueDType,
](ABC):
    """
    A built Faiss index with typed add, search, and save.

    Generic over ``VectorArrayT``, ``FaissIndexT``, and ``ValueT`` so that each
    vector family (float, binary) narrows the vectors, the wrapped Faiss index,
    and the dtype of the search values to its own types. Build one from the
    parameters of a method, or load one from a file.

    Attributes
    ----------
    index : FaissIndexT
        The wrapped Faiss index.
    is_gpu_enabled : bool | None
        Whether a GPU must be available. True raises when there is none, and None
        becomes whether there is one. The index itself always runs on the CPU.
    """

    index: FaissIndexT
    is_gpu_enabled: bool | None = None

    def __post_init__(self) -> None:
        if self.is_gpu_enabled is not None:
            ParameterValidator.require_booleans(is_gpu_enabled=self.is_gpu_enabled)
        gpu_count: int = faiss.get_num_gpus()
        if self.is_gpu_enabled and gpu_count == 0:
            raise ValueError(
                "GPU is not available. Please set is_gpu_enabled to False or None."
            )
        if self.is_gpu_enabled is None:
            self.is_gpu_enabled = gpu_count > 0

    @property
    def dimension(self) -> int:
        """
        Return the dimension the index was built for.

        Returns
        -------
        int
            The number of components per float vector, or bits per binary vector.
        """
        return self.index.d

    @property
    def size(self) -> int:
        """
        Return the number of vectors in the index.

        Returns
        -------
        int
            The stored vector count.
        """
        return self.index.ntotal

    @property
    @abstractmethod
    def vector_width(self) -> int:
        """
        Return the number of array columns a vector occupies.

        Returns
        -------
        int
            The column count of the arrays passed to ``add`` and the search methods.
        """

    @property
    @abstractmethod
    def is_larger_nearer(self) -> bool:
        """
        Return whether a larger search value means a nearer neighbor.

        Returns
        -------
        bool
            True for similarity metrics such as inner product.
        """

    @abstractmethod
    def _add_to_index(self, vectors: VectorArrayT) -> None:
        """
        Train the Faiss index if it needs training, then pass the vectors to it.

        Parameters
        ----------
        vectors : VectorArrayT
            Vectors with shape ``(n, vector_width)``.
        """

    @abstractmethod
    def _search_index(
        self, vectors: VectorArrayT, k: int
    ) -> tuple[NDArray[ValueT], IntegerArray]:
        """
        Query the Faiss index with a batch of vectors.

        Parameters
        ----------
        vectors : VectorArrayT
            Query vectors with shape ``(n_queries, vector_width)``.
        k : int
            The number of nearest neighbors to return per query.

        Returns
        -------
        tuple[NDArray[ValueT], IntegerArray]
            Faiss's values and indices, each with shape ``(n_queries, k)``.
        """

    @abstractmethod
    def _write_index(self, path: str) -> None:
        """
        Write the Faiss index to a file.

        Parameters
        ----------
        path : str
            The path of the file.
        """

    def add(self, vectors: VectorArrayT) -> None:
        """
        Add vectors to the index.

        An index that needs training, such as IVF, is trained on the first
        vectors added.

        Parameters
        ----------
        vectors : VectorArrayT
            Vectors with shape ``(n, vector_width)``.

        Raises
        ------
        ValueError
            If ``vectors`` is not 2-D with ``vector_width`` columns.
        """
        self._validate_vectors(vectors, name="vectors", ndim=2, hint="")
        self._add_to_index(vectors)

    def search_batch(
        self, vectors: VectorArrayT, k: int = 10
    ) -> BatchSearchResult[ValueT]:
        """
        Search the index for the nearest neighbors of a batch of query vectors.

        Parameters
        ----------
        vectors : VectorArrayT
            Query vectors with shape ``(n_queries, vector_width)``. Use
            ``search_single`` for a single query vector.
        k : int
            The number of nearest neighbors to return per query.

        Returns
        -------
        BatchSearchResult[ValueT]
            Nearest neighbors of each query, shape ``(n_queries, k)``.

        Raises
        ------
        ValueError
            If ``vectors`` is not 2-D with ``vector_width`` columns, or ``k`` is
            not positive.
        """
        self._validate_vectors(
            vectors,
            name="vectors",
            ndim=2,
            hint=" Use search_single for a single query vector.",
        )
        ParameterValidator.require_integers(k=k)
        if k <= 0:
            raise ValueError(f"k must be greater than 0. Got {k}.")
        values, indices = self._search_index(vectors, k)
        return BatchSearchResult(
            values=values, indices=indices, is_larger_nearer=self.is_larger_nearer
        )

    def search_single(self, vector: VectorArrayT, k: int = 10) -> SearchResult[ValueT]:
        """
        Search the index for the nearest neighbors of a single query vector.

        Parameters
        ----------
        vector : VectorArrayT
            Query vector with shape ``(vector_width,)``.
        k : int
            The number of nearest neighbors to return.

        Returns
        -------
        SearchResult[ValueT]
            Nearest neighbors of the query, shape ``(k,)``.

        Raises
        ------
        ValueError
            If ``vector`` is not 1-D with ``vector_width`` components, or ``k``
            is not positive.
        """
        self._validate_vectors(
            vector,
            name="vector",
            ndim=1,
            hint=" Use search_batch for a batch of query vectors.",
        )
        batch_vector = cast(VectorArrayT, vector.reshape(1, -1))
        return self.search_batch(batch_vector, k)[0]

    def save(self, path: str) -> None:
        """
        Write the index to a file.

        Parameters
        ----------
        path : str
            The path of the file. Must end with ``.faiss``.

        Raises
        ------
        ValueError
            If ``path`` does not end with ``.faiss``.
        """
        self.validate_path(path)
        self._write_index(path)

    @staticmethod
    def validate_path(path: str) -> None:
        """
        Check that a path names a ``.faiss`` file.

        Parameters
        ----------
        path : str
            The path to check.

        Raises
        ------
        ValueError
            If ``path`` does not end with ``.faiss``.
        """
        ParameterValidator.require_instances(str, path=path)
        if Path(path).suffix != ".faiss":
            raise ValueError(f"Path must end with .faiss. Got {path}.")

    def _validate_vectors(
        self, vectors: VectorArrayT, name: str, ndim: int, hint: str
    ) -> None:
        if vectors.ndim != ndim or vectors.shape[-1] != self.vector_width:
            expected: str = (
                f"(n, {self.vector_width})" if ndim == 2 else f"({self.vector_width},)"
            )
            raise ValueError(
                f"{name} must have shape {expected}. Got {vectors.shape}.{hint}"
            )
