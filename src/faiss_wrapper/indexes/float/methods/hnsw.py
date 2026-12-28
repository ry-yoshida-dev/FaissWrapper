from dataclasses import dataclass
from typing import override

import faiss
from parameter_validator import ParameterValidator

from ..method import FloatIndexMethod
from ..metric import FloatMetric
from ..parameter import FloatIndexParameters


@dataclass(frozen=True)
class FloatHNSWParameters(FloatIndexParameters, method=FloatIndexMethod.HNSW):
    """
    Parameters for Faiss's ``IndexHNSWFlat``: a hierarchical navigable small world graph.

    Attributes
    ----------
    metric : FloatMetric
        The metric that compares vectors. Every metric is supported.
    neighbor_count : int
        Number of links per node (Faiss ``M``); more is more accurate and
        uses more memory.
    construction_candidate_count : int
        Width of the candidate list while adding vectors (Faiss ``efConstruction``).
    search_candidate_count : int
        Width of the candidate list at search time (Faiss ``efSearch``); more
        is more accurate and slower.
    lp_exponent : float | None
        The exponent ``p`` of the ``LP`` metric, which requires it; None for
        every other metric.
    """

    metric: FloatMetric = FloatMetric.L2
    neighbor_count: int = 32
    construction_candidate_count: int = 40
    search_candidate_count: int = 64
    lp_exponent: float | None = None

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(FloatMetric, metric=self.metric)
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
        self.metric.validate_lp_exponent(self.lp_exponent)

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.Index:
        index = faiss.IndexHNSWFlat(
            dimension, self.neighbor_count, self.metric.faiss_metric
        )
        if self.lp_exponent is not None:
            index.metric_arg = self.lp_exponent
            # Distances are computed by the storage, which does not inherit the exponent.
            index.storage.metric_arg = self.lp_exponent
        index.hnsw.efConstruction = self.construction_candidate_count
        index.hnsw.efSearch = self.search_candidate_count
        return index
