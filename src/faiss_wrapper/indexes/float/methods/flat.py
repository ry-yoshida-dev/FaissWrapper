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
    lp_exponent : float | None
        The exponent ``p`` of the ``LP`` metric, which requires it; None for
        every other metric.
    """

    metric: FloatMetric = FloatMetric.L2
    lp_exponent: float | None = None

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(FloatMetric, metric=self.metric)
        self.metric.validate_lp_exponent(self.lp_exponent)

    @override
    def _build_faiss_index(self, dimension: int) -> faiss.Index:
        index = faiss.IndexFlat(dimension, self.metric.faiss_metric)
        if self.lp_exponent is not None:
            index.metric_arg = self.lp_exponent
        return index
