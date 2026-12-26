# result

## Overview

Dataclasses that wrap `search_single` / `search_batch` output, with neighbors sorted nearest-first.

## Components

| Component | Description |
| --------- | ----------- |
| [`single.py`](single.py) | `SearchResult` for one query vector. |
| [`batch.py`](batch.py) | `BatchSearchResult` for a batch of query vectors. |
| [`neighbor_sorter.py`](neighbor_sorter.py) | `NeighborSorter` orders neighbor values nearest-first. |

## Examples

```python
from faiss_wrapper import BatchSearchResult, SearchResult

# Single query
result: SearchResult = index.search_single(query_vector, k=10)
result.nearest_index
filtered: SearchResult = result.filter_by_value(0.5)

# Batch
results: BatchSearchResult = index.search_batch(query_vectors, k=10)
row: SearchResult = results[0]
results.nearest_indices
```
