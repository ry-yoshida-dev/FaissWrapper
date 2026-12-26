# methods

## Overview

One parameter dataclass per `BinaryIndexMethod`, each building the matching Faiss binary index. Each has a preset of its defaults in [config/binary/](../../../config/binary).

## Components

| Component | Description |
| --------- | ----------- |
| [`flat.py`](flat.py) | `BinaryFlatParameters`: exact search. |
| [`ivf.py`](ivf.py) | `BinaryIVFParameters`: inverted file over clusters. |
| [`hnsw.py`](hnsw.py) | `BinaryHNSWParameters`: navigable small world graph. |
| [`hash.py`](hash.py) | `BinaryHashParameters`: a single hash table. |
| [`multi_hash.py`](multi_hash.py) | `BinaryMultiHashParameters`: several hash tables. |
