from dataclasses import dataclass
from typing import override

import faiss
from parameter_validator import ParameterValidator

from ..method import FloatIndexMethod
from ..metric import FloatMetric
from ..parameter import FloatIndexParameters


@dataclass(frozen=True)
class FloatFlatParameters(FloatIndexParameters, method=FloatIndexMethod.FLAT):
    """
    Parameters for Faiss's ``IndexFlat``: exact (brute-force) search.

    Attributes
    ----------
    metric : FloatMetric
        The metric that compares vectors. Every metric is supported.
    """

    metric: FloatMetric = FloatMetric.L2

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(FloatMetric, metric=self.metric)

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.Index:
        return faiss.IndexFlat(dimension, self.metric.faiss_metric)
