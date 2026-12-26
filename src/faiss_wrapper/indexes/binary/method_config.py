from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from dataclass_initializer import DataclassInitializer

from .index import BinaryIndex
from .method import BinaryIndexMethod
from .parameter import BinaryIndexParameters


@dataclass(frozen=True, eq=False)
class BinaryIndexMethodConfig:
    """
    A binary index method and its parameters, as written in a config section.

    Builds from a section such as ``{method: MultiHash, parameters: {table_count: 8}}``
    through DataclassInitializer or DictConfigHandler. The parameters are
    validated on construction, and two configs are equal when they build equal
    parameters.

    Attributes
    ----------
    method : BinaryIndexMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass; missing fields take their defaults.
    """

    method: BinaryIndexMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BinaryIndexMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    @override
    def __hash__(self) -> int:
        return hash(self.build_parameters())

    def build_parameters(self) -> BinaryIndexParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        BinaryIndexParameters
            The parameters.
        """
        return DataclassInitializer.build(
            BinaryIndexParameters.type_of(self.method), self.parameters
        )

    def build_index(
        self, dimension: int, is_gpu_enabled: bool | None = None
    ) -> BinaryIndex:
        """
        Build an empty index of the method for vectors of a bit count.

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
        """
        return self.build_parameters().build_index(dimension, is_gpu_enabled)
