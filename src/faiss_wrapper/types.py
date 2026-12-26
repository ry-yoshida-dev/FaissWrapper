"""NumPy array type aliases for Faiss vector operations."""

from __future__ import annotations

import numpy as np
from array_type import IntegerArray
from numpy.typing import NDArray

type NumericDType = np.integer | np.unsignedinteger | np.floating
type FloatDType = np.floating
type BinaryDType = np.unsignedinteger
type IndexDType = np.integer

# Unsigned integers are left out, because negating them to rank larger values first wraps around.
type ValueDType = np.signedinteger | np.floating

type VectorArray = NDArray[NumericDType]
type FloatVectorArray = NDArray[FloatDType]
type BinaryVectorArray = NDArray[BinaryDType]
type SearchResultArrays[ValueT: ValueDType] = tuple[NDArray[ValueT], IntegerArray]

__all__ = [
    "BinaryDType",
    "BinaryVectorArray",
    "FloatDType",
    "FloatVectorArray",
    "IndexDType",
    "NumericDType",
    "SearchResultArrays",
    "ValueDType",
    "VectorArray",
]
