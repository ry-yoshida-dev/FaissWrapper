from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import faiss
from parameter_validator import ParameterValidator

from .index import FloatIndex
from .method import FloatIndexMethod


class FloatIndexParameters(ABC):
    """
    Base class for the parameters of a float index method.

    Each concrete subclass names its method in the class statement, such as
    ``class FloatHNSWParameters(FloatIndexParameters, method=FloatIndexMethod.HNSW)``,
    which registers it so that the method's parameter type can be looked up.

    Attributes
    ----------
    method : FloatIndexMethod
        The method these parameters configure.
    """

    method: ClassVar[FloatIndexMethod]
    _types: ClassVar[dict[FloatIndexMethod, type[FloatIndexParameters]]] = {}

    def __init_subclass__(cls, *, method: FloatIndexMethod) -> None:
        super().__init_subclass__()
        if method in FloatIndexParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        FloatIndexParameters._types[method] = cls

    @staticmethod
    def type_of(method: FloatIndexMethod) -> type[FloatIndexParameters]:
        """
        Get the parameter type of a method.

        Parameters
        ----------
        method : FloatIndexMethod
            The method.

        Returns
        -------
        type[FloatIndexParameters]
            The registered parameter type.
        """
        return FloatIndexParameters._types[method]

    def build_index(
        self, dimension: int, is_gpu_enabled: bool | None = None
    ) -> FloatIndex:
        """
        Build an empty index for vectors of a dimension.

        Parameters
        ----------
        dimension : int
            The number of components per vector.
        is_gpu_enabled : bool | None
            Whether a GPU must be available; see ``Index``.

        Returns
        -------
        FloatIndex
            The empty index.

        Raises
        ------
        ValueError
            If ``dimension`` is not positive or does not suit the parameters,
            or a GPU is required and there is none.
        """
        ParameterValidator.require_integers(dimension=dimension)
        if dimension <= 0:
            raise ValueError(f"dimension must be greater than 0. Got {dimension}.")
        return FloatIndex(
            index=self._build_faiss_index(dimension), is_gpu_enabled=is_gpu_enabled
        )

    @abstractmethod
    def _build_faiss_index(self, dimension: int) -> faiss.Index:
        """
        Build the empty Faiss index.

        Parameters
        ----------
        dimension : int
            The number of components per vector, already checked to be positive.

        Returns
        -------
        faiss.Index
            The empty Faiss index.
        """
