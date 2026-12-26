# result

## Overview

Dataclasses that wrap `search_single` / `search_batch` output, with neighbors sorted nearest-first. Both are generic over the dtype of `values`: `np.float32` from a float index, and `np.int32` (Hamming distances) from a binary index.

## Components

| Component | Description |
| --------- | ----------- |
| [`single.py`](single.py) | `SearchResult` for one query vector. |
| [`batch.py`](batch.py) | `BatchSearchResult` for a batch of query vectors. |
| [`neighbor_sorter.py`](neighbor_sorter.py) | `NeighborSorter` orders neighbor values nearest-first. |

## Examples

```python
import numpy as np

from faiss_wrapper import BatchSearchResult, SearchResult

# Single query
result: SearchResult[np.float32] = index.search_single(query_vector, k=10)
result.nearest_index
filtered: SearchResult[np.float32] = result.filter_by_value(0.5)

# Batch
results: BatchSearchResult[np.float32] = index.search_batch(query_vectors, k=10)
row: SearchResult[np.float32] = results[0]
results.nearest_indices
```
