from dataclasses import dataclass
from typing import override

import faiss

from ..method import BinaryIndexMethod
from ..parameter import BinaryIndexParameters


@dataclass(frozen=True)
class BinaryFlatParameters(BinaryIndexParameters, method=BinaryIndexMethod.FLAT):
    """
    Parameters for Faiss's ``IndexBinaryFlat``: exact (brute-force) search.

    The method has no parameters beyond the dimension given at build time.
    """

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.IndexBinary:
        return faiss.IndexBinaryFlat(dimension)
