from dataclasses import dataclass
from typing import override

import faiss
from parameter_validator import ParameterValidator

from ..method import BinaryIndexMethod
from ..parameter import BinaryIndexParameters


@dataclass(frozen=True)
class BinaryHNSWParameters(BinaryIndexParameters, method=BinaryIndexMethod.HNSW):
    """
    Parameters for Faiss's ``IndexBinaryHNSW``: a hierarchical navigable small world graph.

    Attributes
    ----------
    neighbor_count : int
        Number of links per node (Faiss ``M``); more is more accurate and
        uses more memory.
    construction_candidate_count : int
        Width of the candidate list while adding vectors (Faiss ``efConstruction``).
    search_candidate_count : int
        Width of the candidate list at search time (Faiss ``efSearch``); more
        is more accurate and slower.
    """

    neighbor_count: int = 32
    construction_candidate_count: int = 40
    search_candidate_count: int = 64

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(
            neighbor_count=self.neighbor_count,
            construction_candidate_count=self.construction_candidate_count,
            search_candidate_count=self.search_candidate_count,
        )
        if self.neighbor_count <= 0:
            raise ValueError("neighbor_count must be greater than 0.")
        if self.construction_candidate_count <= 0:
            raise ValueError("construction_candidate_count must be greater than 0.")
        if self.search_candidate_count <= 0:
            raise ValueError("search_candidate_count must be greater than 0.")

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.IndexBinary:
        index = faiss.IndexBinaryHNSW(dimension, self.neighbor_count)
        # The Faiss stubs type IndexBinaryHNSW.hnsw as Any; it is the same HNSW graph as the float index.
        hnsw: faiss.HNSW = index.hnsw  # pyright: ignore[reportAny]
        hnsw.efConstruction = self.construction_candidate_count
        hnsw.efSearch = self.search_candidate_count
        return index
