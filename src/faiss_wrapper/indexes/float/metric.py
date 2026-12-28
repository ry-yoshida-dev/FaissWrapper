from __future__ import annotations

from enum import Enum

import faiss
from parameter_validator import ParameterValidator


class FloatMetric(Enum):
    """
    Metric that compares float vectors.

    Attributes
    ----------
    L1
        L1 (Manhattan) distance.
    L2
        Squared L2 (Euclidean) distance.
    INNER_PRODUCT
        Inner product similarity; a larger value is nearer.
    LINF
        L-infinity (Chebyshev) distance.
    LP
        Lp distance without the final root, ``sum(abs(x - y) ** p)``; the index
        parameters give ``p`` as ``lp_exponent``.
    CANBERRA
        Canberra distance.
    BRAY_CURTIS
        Bray-Curtis distance.
    JENSEN_SHANNON
        Jensen-Shannon divergence.
    """

    L1 = "l1"
    L2 = "l2"
    INNER_PRODUCT = "inner_product"
    LINF = "linf"
    LP = "lp"
    CANBERRA = "canberra"
    BRAY_CURTIS = "bray_curtis"
    JENSEN_SHANNON = "jensen_shannon"

    @property
    def faiss_metric(self) -> faiss.MetricType:
        """
        Return the corresponding Faiss metric constant.

        Returns
        -------
        faiss.MetricType
            Faiss metric identifier, such as ``faiss.METRIC_L2``.
        """
        match self:
            case FloatMetric.L1:
                return faiss.METRIC_L1
            case FloatMetric.L2:
                return faiss.METRIC_L2
            case FloatMetric.INNER_PRODUCT:
                return faiss.METRIC_INNER_PRODUCT
            case FloatMetric.LINF:
                return faiss.METRIC_Linf
            case FloatMetric.LP:
                return faiss.METRIC_Lp
            case FloatMetric.CANBERRA:
                return faiss.METRIC_Canberra
            case FloatMetric.BRAY_CURTIS:
                return faiss.METRIC_BrayCurtis
            case FloatMetric.JENSEN_SHANNON:
                return faiss.METRIC_JensenShannon

    @property
    def is_larger_nearer(self) -> bool:
        """
        Return whether a larger value means a nearer (more similar) neighbor.

        Returns
        -------
        bool
            True for the inner product similarity; False for distance metrics.
        """
        match self:
            case FloatMetric.INNER_PRODUCT:
                return True
            case _:
                return False

    def validate_lp_exponent(self, lp_exponent: float | None) -> None:
        """
        Check that an exponent is given exactly when the metric needs one.

        Parameters
        ----------
        lp_exponent : float | None
            The exponent ``p`` of ``LP``; None for every other metric.

        Raises
        ------
        TypeError
            If ``lp_exponent`` is not a real number.
        ValueError
            If ``lp_exponent`` is missing for ``LP``, given for another metric,
            not finite, or not positive.
        """
        if self is not FloatMetric.LP:
            if lp_exponent is not None:
                raise ValueError(
                    f"lp_exponent applies only to the lp metric. Got the {self.value} metric."
                )
            return
        if lp_exponent is None:
            raise ValueError("The lp metric requires lp_exponent.")
        ParameterValidator.require_finite_numbers(lp_exponent=lp_exponent)
        if lp_exponent <= 0:
            raise ValueError(f"lp_exponent must be greater than 0. Got {lp_exponent}.")
