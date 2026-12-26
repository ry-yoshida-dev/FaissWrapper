# methods

## Overview

One parameter dataclass per `FloatIndexMethod`, each building the matching Faiss index. Each has a preset of its defaults in [config/float/](../../../config/float).

## Components

| Component | Description |
| --------- | ----------- |
| [`flat.py`](flat.py) | `FloatFlatParameters`: exact search with any metric. |
| [`ivf.py`](ivf.py) | `FloatIVFParameters`: inverted file over clusters. |
| [`ivfpq.py`](ivfpq.py) | `FloatIVFPQParameters`: inverted file with product quantization, L2 or inner product. |
| [`hnsw.py`](hnsw.py) | `FloatHNSWParameters`: navigable small world graph. |
| [`lsh.py`](lsh.py) | `FloatLSHParameters`: locality-sensitive hashing searched by Hamming distance. |
