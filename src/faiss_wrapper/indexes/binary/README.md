# binary

## Overview

Faiss indexes of packed binary vectors (uint8, `dimension // 8` bytes per vector), searched by Hamming distance. A `BinaryIndexMethodConfig` names a `BinaryIndexMethod` and its parameters, builds that method's parameter dataclass, and builds an empty `BinaryIndex` for a bit count.

## Components

| Component | Description |
| --------- | ----------- |
| [`method.py`](method.py) | `BinaryIndexMethod`: the supported index methods. |
| [`method_config.py`](method_config.py) | `BinaryIndexMethodConfig`: a method and its parameters, as written in a config section. |
| [`parameter.py`](parameter.py) | `BinaryIndexParameters`: base of the parameter dataclasses, registered by method. |
| [`index.py`](index.py) | `BinaryIndex`: a built index with add, search, save, and load. |
| [methods/](methods/README.md) | One parameter dataclass per method. |

## Examples

```python
config = BinaryIndexMethodConfig(BinaryIndexMethod.MULTI_HASH, {"table_count": 8})
index = config.build_index(dimension=256)
index.add(packed_hashes)
index.save("hashes.faiss")
results = BinaryIndex.load("hashes.faiss").search_batch(packed_queries, k=5)
```
