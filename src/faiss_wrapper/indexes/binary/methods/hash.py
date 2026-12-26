from dataclasses import dataclass
from typing import override

import faiss
from parameter_validator import ParameterValidator

from ..method import BinaryIndexMethod
from ..parameter import BinaryIndexParameters


@dataclass(frozen=True)
class BinaryHashParameters(BinaryIndexParameters, method=BinaryIndexMethod.HASH):
    """
    Parameters for Faiss's ``IndexBinaryHash``: a single hash table.

    The leading ``hash_bit_count`` bits of a vector are its bucket key. More
    bits narrow the candidates, but vectors that differ in those bits may not
    share a bucket.

    Attributes
    ----------
    hash_bit_count : int
        Number of leading bits used as the bucket key (Faiss ``b``); at most
        the dimension.
    """

    hash_bit_count: int = 12

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(hash_bit_count=self.hash_bit_count)
        if self.hash_bit_count <= 0:
            raise ValueError("hash_bit_count must be greater than 0.")

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.IndexBinary:
        if self.hash_bit_count > dimension:
            raise ValueError(
                f"hash_bit_count ({self.hash_bit_count}) cannot exceed dimension ({dimension})."
            )
        return faiss.IndexBinaryHash(dimension, self.hash_bit_count)
