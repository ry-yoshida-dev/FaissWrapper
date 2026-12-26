# float

## Overview

Faiss indexes of float32 vectors. A `FloatIndexMethodConfig` names a `FloatIndexMethod` and its parameters, builds that method's parameter dataclass, and builds an empty `FloatIndex` for a dimension.

## Components

| Component | Description |
| --------- | ----------- |
| [`method.py`](method.py) | `FloatIndexMethod`: the supported index methods. |
| [`method_config.py`](method_config.py) | `FloatIndexMethodConfig`: a method and its parameters, as written in a config section. |
| [`parameter.py`](parameter.py) | `FloatIndexParameters`: base of the parameter dataclasses, registered by method. |
| [`metric.py`](metric.py) | `FloatMetric`: distance and similarity metrics. |
| [`index.py`](index.py) | `FloatIndex`: a built index with add, search, save, and load. |
| [methods/](methods/README.md) | One parameter dataclass per method. |

## Examples

```python
config = FloatIndexMethodConfig(FloatIndexMethod.HNSW, {"metric": "inner_product"})
index = config.build_index(dimension=64)
index = FloatIVFParameters(cluster_count=256).build_index(dimension=64)
```
