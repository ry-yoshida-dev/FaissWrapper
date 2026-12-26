from __future__ import annotations

from enum import Enum

import faiss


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
        Lp distance.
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
