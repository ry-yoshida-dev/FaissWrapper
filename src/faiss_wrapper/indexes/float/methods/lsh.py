from dataclasses import dataclass
from typing import override

import faiss
from parameter_validator import ParameterValidator

from ..method import FloatIndexMethod
from ..parameter import FloatIndexParameters


@dataclass(frozen=True)
class FloatLSHParameters(FloatIndexParameters, method=FloatIndexMethod.LSH):
    """
    Parameters for Faiss's ``IndexLSH``: locality-sensitive hashing.

    Vectors are hashed by random projections and searched by the Hamming
    distance of their hashes, so there is no metric to choose.

    Attributes
    ----------
    hash_bit_count : int
        Number of bits of each hash, the number of projections (Faiss ``nbits``).
    is_data_rotated : bool
        Whether vectors are randomly rotated before hashing (Faiss ``rotate_data``).
    is_thresholds_trained : bool
        Whether the projection thresholds are trained on the first vectors
        added (Faiss ``train_thresholds``); otherwise each threshold is 0.
    """

    hash_bit_count: int = 128
    is_data_rotated: bool = True
    is_thresholds_trained: bool = False

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(hash_bit_count=self.hash_bit_count)
        ParameterValidator.require_booleans(
            is_data_rotated=self.is_data_rotated,
            is_thresholds_trained=self.is_thresholds_trained,
        )
        if self.hash_bit_count <= 0:
            raise ValueError("hash_bit_count must be greater than 0.")

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.Index:
        return faiss.IndexLSH(
            dimension,
            self.hash_bit_count,
            self.is_data_rotated,
            self.is_thresholds_trained,
        )
