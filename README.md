# FaissWrapper

## Overview

FaissWrapper provides a typed interface for [FAISS](https://github.com/facebookresearch/faiss) similarity search. Each index method has a parameter dataclass, buildable from a Hydra YAML section of `method` + `parameters` through [DataclassInitializer](https://github.com/ry-yoshida-dev/DataclassInitializer) or DictConfigHandler, with a packaged preset of its defaults in [config/](src/faiss_wrapper/config/README.md). The parameters build an empty index for a dimension; the index adds, searches, saves, and loads vectors, and returns neighbors sorted nearest-first. Indexes always run on the CPU; `is_gpu_enabled` only checks whether a GPU is available.

| Family | Method | Metrics | Description |
| ------ | ------ | ------- | ----------- |
| Float | `Flat` | Every `FloatMetric`; `lp` requires `lp_exponent` | Exact (brute-force) search. |
| Float | `IVF` | Every `FloatMetric`; `lp` requires `lp_exponent` | Inverted file over clusters; trained on the first vectors added. |
| Float | `IVFPQ` | `l2`, `inner_product` | Inverted file with product quantization; trained on the first vectors added. |
| Float | `HNSW` | Every `FloatMetric`; `lp` requires `lp_exponent` | Hierarchical navigable small world graph. |
| Float | `LSH` | Hamming of the hashes | Locality-sensitive hashing. |
| Binary | `Flat` | Hamming | Exact (brute-force) search. |
| Binary | `IVF` | Hamming | Inverted file over clusters; trained on the first vectors added. |
| Binary | `HNSW` | Hamming | Hierarchical navigable small world graph. |
| Binary | `Hash` | Hamming | A single hash table keyed by leading bits. |
| Binary | `MultiHash` | Hamming | Several hash tables. |

## Installation

```bash
uv pip install faiss-wrapper --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

## Usage

```python
import numpy as np

from faiss_wrapper import FloatHNSWParameters, FloatIndex, FloatMetric

rng = np.random.default_rng(42)
database = rng.random((1_000, 64), dtype=np.float32)
queries = rng.random((5, 64), dtype=np.float32)

index = FloatHNSWParameters(metric=FloatMetric.INNER_PRODUCT).build_index(dimension=64)
index.add(database)
results = index.search_batch(queries, k=10)  # results.values, results.indices
result = index.search_single(queries[0], k=10)
index.save("my_index.faiss")
index = FloatIndex.load("my_index.faiss")
```

From a config section:

```yaml
index:
  method: IVF
  parameters:
    metric: l2
    cluster_count: 256
    probe_count: 8
```

```python
from dictconfig_handler import DictConfigHandler

from faiss_wrapper import FloatIndexMethodConfig

config = DictConfigHandler(cfg).build_dataclass(FloatIndexMethodConfig, "index")
index = config.build_index(dimension=database.shape[1])
```
