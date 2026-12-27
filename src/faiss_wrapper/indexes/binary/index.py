from __future__ import annotations

from dataclasses import dataclass
from typing import cast, override

import faiss
import numpy as np
from array_type import IntegerArray
from numpy.typing import NDArray
from parameter_validator import ParameterValidator

from ...types import BinaryVectorArray
from ..index import Index


@dataclass
class BinaryIndex(Index[BinaryVectorArray, faiss.IndexBinary, np.int32]):
    """
    A built Faiss index of packed binary vectors, searched by Hamming distance.

    Vectors are uint8 arrays of shape ``(n, dimension // 8)``, where
    ``dimension`` is the number of bits per vector.

    Attributes
    ----------
    index : faiss.IndexBinary
        The wrapped Faiss index.
    is_gpu_enabled : bool | None
        Whether a GPU must be available; see ``Index``.
    """

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_instances(faiss.IndexBinary, index=self.index)

    @classmethod
    def load(cls, path: str, is_gpu_enabled: bool | None = None) -> BinaryIndex:
        """
        Read an index from a file written by ``save``.

        Parameters
        ----------
        path : str
            The path of the file. Must end with ``.faiss``.
        is_gpu_enabled : bool | None
            Whether a GPU must be available; see ``Index``.

        Returns
        -------
        BinaryIndex
            The index with its stored vectors.

        Raises
        ------
        ValueError
            If ``path`` does not end with ``.faiss``, or a GPU is required and
            there is none.
        """
        cls.validate_path(path)
        return cls(index=faiss.read_index_binary(path), is_gpu_enabled=is_gpu_enabled)

    @property
    @override
    def vector_width(self) -> int:
        return self.index.code_size

    @property
    @override
    def is_larger_nearer(self) -> bool:
        return False

    @override
    def _add_to_index(self, vectors: BinaryVectorArray) -> None:
        # The Faiss stubs overload on torch.Tensor, which is unknown without torch installed.
        if not self.index.is_trained:
            self.index.train(vectors)  # pyright: ignore[reportUnknownMemberType]
        self.index.add(vectors)  # pyright: ignore[reportUnknownMemberType]

    @override
    def _search_index(
        self, vectors: BinaryVectorArray, k: int
    ) -> tuple[NDArray[np.int32], IntegerArray]:
        # The Faiss stubs overload on torch.Tensor, which is unknown without torch installed.
        return cast(
            tuple[NDArray[np.int32], IntegerArray],
            self.index.search(vectors, k),  # pyright: ignore[reportUnknownMemberType]
        )

    @override
    def _write_index(self, path: str) -> None:
        faiss.write_index_binary(self.index, path)
