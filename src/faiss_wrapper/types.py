"""NumPy array type aliases for Faiss vector operations."""

from __future__ import annotations

import numpy as np
from array_type import FloatArray, IntegerArray
from numpy.typing import NDArray

type NumericDType = np.integer | np.unsignedinteger | np.floating
type FloatDType = np.floating
type BinaryDType = np.unsignedinteger
type IndexDType = np.integer

type VectorArray = NDArray[NumericDType]
type FloatVectorArray = NDArray[FloatDType]
type BinaryVectorArray = NDArray[BinaryDType]
type SearchResultArrays = tuple[FloatArray, IntegerArray]

__all__ = [
    "BinaryDType",
    "BinaryVectorArray",
    "FloatDType",
    "FloatVectorArray",
    "IndexDType",
    "NumericDType",
    "SearchResultArrays",
    "VectorArray",
]
