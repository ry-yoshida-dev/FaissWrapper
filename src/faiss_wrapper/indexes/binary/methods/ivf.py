from dataclasses import dataclass
from typing import override

import faiss
from parameter_validator import ParameterValidator

from ..method import BinaryIndexMethod
from ..parameter import BinaryIndexParameters


@dataclass(frozen=True)
class BinaryIVFParameters(BinaryIndexParameters, method=BinaryIndexMethod.IVF):
    """
    Parameters for Faiss's ``IndexBinaryIVF``: an inverted file over clusters.

    The index is trained on the first vectors added, which must number at
    least ``cluster_count``.

    Attributes
    ----------
    cluster_count : int
        Number of clusters (Voronoi cells) of the coarse quantizer (Faiss ``nlist``).
    probe_count : int
        Number of clusters visited per query (Faiss ``nprobe``); more is
        more accurate and slower.
    """

    cluster_count: int = 100
    probe_count: int = 1

    def __post_init__(self) -> None:
        ParameterValidator.require_integers(
            cluster_count=self.cluster_count, probe_count=self.probe_count
        )
        if self.cluster_count <= 0:
            raise ValueError("cluster_count must be greater than 0.")
        if self.probe_count <= 0:
            raise ValueError("probe_count must be greater than 0.")

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.IndexBinary:
        quantizer = faiss.IndexBinaryFlat(dimension)
        index = faiss.IndexBinaryIVF(quantizer, dimension, self.cluster_count)
        index.nprobe = self.probe_count
        return index
