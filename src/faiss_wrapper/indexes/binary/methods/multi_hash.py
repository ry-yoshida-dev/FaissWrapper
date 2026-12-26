from dataclasses import dataclass
from typing import override

import faiss
from parameter_validator import ParameterValidator

from ..method import BinaryIndexMethod
from ..parameter import BinaryIndexParameters


@dataclass(frozen=True)
class BinaryMultiHashParameters(
    BinaryIndexParameters, method=BinaryIndexMethod.MULTI_HASH
):
    """
    Parameters for Faiss's ``IndexBinaryMultiHash``: several hash tables.

    Each table keys its buckets by its own range of bits, so more tables
    improve recall at the cost of build and search time.

    Attributes
    ----------
    table_count : int
        Number of hash tables (Faiss ``nhash``).
    hash_bit_count : int
        Number of bits that key each table (Faiss ``b``). ``table_count *
        hash_bit_count`` is at most the dimension.
    """

    table_count: int = 4
    hash_bit_count: int = 12

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(
            table_count=self.table_count, hash_bit_count=self.hash_bit_count
        )
        if self.table_count <= 0:
            raise ValueError("table_count must be greater than 0.")
        if self.hash_bit_count <= 0:
            raise ValueError("hash_bit_count must be greater than 0.")

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.IndexBinary:
        if self.table_count * self.hash_bit_count > dimension:
            raise ValueError(
                f"table_count * hash_bit_count ({self.table_count * self.hash_bit_count}) cannot exceed dimension ({dimension}); each table keys on its own bits."
            )
        return faiss.IndexBinaryMultiHash(
            dimension, self.table_count, self.hash_bit_count
        )
