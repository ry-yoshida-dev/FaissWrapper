from dataclasses import dataclass
from typing import override

import faiss
from parameter_validator import ParameterValidator

from ..method import FloatIndexMethod
from ..metric import FloatMetric
from ..parameter import FloatIndexParameters


@dataclass(frozen=True)
class FloatIVFParameters(FloatIndexParameters, method=FloatIndexMethod.IVF):
    """
    Parameters for Faiss's ``IndexIVFFlat``: an inverted file over clusters.

    The index is trained on the first vectors added, which must number at
    least ``cluster_count``.

    Attributes
    ----------
    metric : FloatMetric
        The metric that compares vectors. Every metric is supported.
    cluster_count : int
        Number of clusters (Voronoi cells) of the coarse quantizer (Faiss ``nlist``).
    probe_count : int
        Number of clusters visited per query (Faiss ``nprobe``); more is
        more accurate and slower.
    lp_exponent : float | None
        The exponent ``p`` of the ``LP`` metric, which requires it; None for
        every other metric.
    """

    metric: FloatMetric = FloatMetric.L2
    cluster_count: int = 100
    probe_count: int = 1
    lp_exponent: float | None = None

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(FloatMetric, metric=self.metric)
        ParameterValidator.require_integers(
            cluster_count=self.cluster_count, probe_count=self.probe_count
        )
        if self.cluster_count <= 0:
            raise ValueError("cluster_count must be greater than 0.")
        if self.probe_count <= 0:
            raise ValueError("probe_count must be greater than 0.")
        self.metric.validate_lp_exponent(self.lp_exponent)

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.Index:
        quantizer = faiss.IndexFlat(dimension, self.metric.faiss_metric)
        index = faiss.IndexIVFFlat(
            quantizer, dimension, self.cluster_count, self.metric.faiss_metric
        )
        if self.lp_exponent is not None:
            quantizer.metric_arg = self.lp_exponent
            index.metric_arg = self.lp_exponent
        index.nprobe = self.probe_count
        return index
