from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from .index import FloatIndex
from .method import FloatIndexMethod
from .parameter import FloatIndexParameters


@dataclass(frozen=True, eq=False)
class FloatIndexMethodConfig:
    """
    A float index method and its parameters, as written in a config section.

    Builds from a section such as ``{method: HNSW, parameters: {neighbor_count: 16}}``
    through DataclassInitializer or DictConfigHandler. The parameters are
    validated on construction, and two configs are equal when they build equal
    parameters.

    Attributes
    ----------
    method : FloatIndexMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass; missing fields take their defaults.
    """

    method: FloatIndexMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FloatIndexMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    @override
    def __hash__(self) -> int:
        return hash(self.build_parameters())

    def build_parameters(self) -> FloatIndexParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        FloatIndexParameters
            The parameters.
        """
        return DataclassInitializer.build(
            FloatIndexParameters.type_of(self.method), self.parameters
        )

    def build_index(
        self, dimension: int, is_gpu_enabled: bool | None = None
    ) -> FloatIndex:
        """
        Build an empty index of the method for vectors of a dimension.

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
        """
        return self.build_parameters().build_index(dimension, is_gpu_enabled)
