"""NumPy array type aliases for Faiss vectors."""

import numpy as np
from numpy.typing import NDArray

type NumericDType = np.integer | np.unsignedinteger | np.floating
type FloatDType = np.floating
type BinaryDType = np.unsignedinteger

# Unsigned integers are left out, because negating them to rank larger values first wraps around.
type ValueDType = np.signedinteger | np.floating

type VectorArray = NDArray[NumericDType]
type FloatVectorArray = NDArray[FloatDType]
type BinaryVectorArray = NDArray[BinaryDType]

__all__ = [
    "BinaryDType",
    "BinaryVectorArray",
    "FloatDType",
    "FloatVectorArray",
    "NumericDType",
    "ValueDType",
    "VectorArray",
]
