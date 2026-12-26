from dataclasses import dataclass
from typing import override

import faiss
from parameter_validator import ParameterValidator

from ..method import FloatIndexMethod
from ..metric import FloatMetric
from ..parameter import FloatIndexParameters


@dataclass(frozen=True)
class FloatIVFPQParameters(FloatIndexParameters, method=FloatIndexMethod.IVFPQ):
    """
    Parameters for Faiss's ``IndexIVFPQ``: an inverted file with product quantization.

    The index is trained on the first vectors added, which must number at
    least ``cluster_count`` and ``2 ** bits_per_subquantizer``.

    Attributes
    ----------
    metric : FloatMetric
        The metric that compares vectors: ``L2`` or ``INNER_PRODUCT``.
    cluster_count : int
        Number of clusters of the coarse quantizer (Faiss ``nlist``).
    subquantizer_count : int
        Number of subquantizers (Faiss ``m``); the dimension must be divisible by it.
    bits_per_subquantizer : int
        Number of bits of each subquantizer code (Faiss ``nbits``).
    probe_count : int
        Number of clusters visited per query (Faiss ``nprobe``).
    """

    metric: FloatMetric = FloatMetric.L2
    cluster_count: int = 100
    subquantizer_count: int = 8
    bits_per_subquantizer: int = 8
    probe_count: int = 10

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(FloatMetric, metric=self.metric)
        ParameterValidator.require_integers(
            cluster_count=self.cluster_count,
            subquantizer_count=self.subquantizer_count,
            bits_per_subquantizer=self.bits_per_subquantizer,
            probe_count=self.probe_count,
        )
        if self.metric not in (FloatMetric.L2, FloatMetric.INNER_PRODUCT):
            raise ValueError(
                f"IVFPQ supports only the l2 and inner_product metrics. Got {self.metric.value}."
            )
        if self.cluster_count <= 0:
            raise ValueError("cluster_count must be greater than 0.")
        if self.subquantizer_count <= 0:
            raise ValueError("subquantizer_count must be greater than 0.")
        if self.bits_per_subquantizer <= 0:
            raise ValueError("bits_per_subquantizer must be greater than 0.")
        if self.probe_count <= 0:
            raise ValueError("probe_count must be greater than 0.")

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.Index:
        if dimension % self.subquantizer_count != 0:
            raise ValueError(
                f"dimension ({dimension}) must be divisible by subquantizer_count ({self.subquantizer_count})."
            )
        quantizer = faiss.IndexFlat(dimension, self.metric.faiss_metric)
        index = faiss.IndexIVFPQ(
            quantizer,
            dimension,
            self.cluster_count,
            self.subquantizer_count,
            self.bits_per_subquantizer,
            self.metric.faiss_metric,
        )
        index.nprobe = self.probe_count
        return index
