from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import faiss
from parameter_validator import ParameterValidator

from .index import BinaryIndex
from .method import BinaryIndexMethod


class BinaryIndexParameters(ABC):
    """
    Base class for the parameters of a binary index method.

    Each concrete subclass names its method in the class statement, such as
    ``class BinaryHNSWParameters(BinaryIndexParameters, method=BinaryIndexMethod.HNSW)``,
    which registers it so that the method's parameter type can be looked up.

    Attributes
    ----------
    method : BinaryIndexMethod
        The method these parameters configure.
    """

    method: ClassVar[BinaryIndexMethod]
    _types: ClassVar[dict[BinaryIndexMethod, type[BinaryIndexParameters]]] = {}

    def __init_subclass__(cls, *, method: BinaryIndexMethod) -> None:
        super().__init_subclass__()
        if method in BinaryIndexParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        BinaryIndexParameters._types[method] = cls

    @staticmethod
    def type_of(method: BinaryIndexMethod) -> type[BinaryIndexParameters]:
        """
        Get the parameter type of a method.

        Parameters
        ----------
        method : BinaryIndexMethod
            The method.

        Returns
        -------
        type[BinaryIndexParameters]
            The registered parameter type.
        """
        return BinaryIndexParameters._types[method]

    def build_index(
        self, dimension: int, is_gpu_enabled: bool | None = None
    ) -> BinaryIndex:
        """
        Build an empty index for vectors of a bit count.

        Parameters
        ----------
        dimension : int
            The number of bits per vector, a multiple of 8.
        is_gpu_enabled : bool | None
            Whether a GPU must be available; see ``Index``.

        Returns
        -------
        BinaryIndex
            The empty index.

        Raises
        ------
        ValueError
            If ``dimension`` is not a positive multiple of 8 or does not suit
            the parameters, or a GPU is required and there is none.
        """
        ParameterValidator.require_integers(dimension=dimension)
        if dimension <= 0 or dimension % 8 != 0:
            raise ValueError(
                f"dimension (bits per vector) must be a positive multiple of 8. Got {dimension}."
            )
        return BinaryIndex(
            index=self._build_faiss_index(dimension), is_gpu_enabled=is_gpu_enabled
        )

    @abstractmethod
    def _build_faiss_index(self, dimension: int) -> faiss.IndexBinary:
        """
        Build the empty Faiss index.

        Parameters
        ----------
        dimension : int
            The number of bits per vector, already checked to be a positive
            multiple of 8.

        Returns
        -------
        faiss.IndexBinary
            The empty Faiss index.
        """
