import numpy as np
from array_type import IntegerArray
from numpy.typing import NDArray

from ..types import ValueDType


class NeighborSorter:
    """
    Order Faiss neighbors nearest-first.

    "Nearest" means the smallest value for distance metrics (e.g. L2) and the
    largest value for similarity metrics (e.g. inner product).
    """

    @staticmethod
    def order_of[ValueT: ValueDType](
        values: NDArray[ValueT], *, is_larger_nearer: bool
    ) -> IntegerArray:
        """
        Get the positions that sort each row of neighbor values nearest-first.

        Parameters
        ----------
        values : NDArray[ValueT]
            Neighbor values with shape ``(k,)`` or ``(n_queries, k)``.
        is_larger_nearer : bool
            Whether a larger value means a nearer neighbor.

        Returns
        -------
        IntegerArray
            Positions along the last axis, with the shape of ``values``. The
            sort is stable, so ties keep the order Faiss returned.
        """
        keys: NDArray[ValueT] = -values if is_larger_nearer else values
        return np.argsort(keys, axis=-1, kind="stable")
