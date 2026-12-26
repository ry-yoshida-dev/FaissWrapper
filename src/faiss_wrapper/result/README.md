# result

## Overview

Dataclasses that wrap `search_single` / `search_batch` output, with neighbors sorted nearest-first. Both are generic over the dtype of `values`: `np.float32` from a float search, and `np.int32` (Hamming distances) from a binary search.

## Components

| Component | Description |
| --------- | ----------- |
| [`single.py`](single.py) | `FaissResult` for one query vector. |
| [`batch.py`](batch.py) | `FaissResults` for multiple queries. |
| [`utils.py`](utils.py) | `NeighborSorter` sorts value/index pairs nearest-first. |

## Examples

```python
import numpy as np

from faiss_wrapper import FaissResult, FaissResults

# Single query
result: FaissResult[np.float32] = manager.search_single(single_vector, k=10)
result.nearest_value
result.values[0]
filtered: FaissResult[np.float32] = result.filter_by_value(0.5)

# Batch
results: FaissResults[np.float32] = manager.search_batch(query_vectors, k=10)
row: FaissResult[np.float32] = results[0]
results.neighbor_count
```
