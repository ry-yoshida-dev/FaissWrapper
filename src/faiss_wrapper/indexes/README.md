# indexes

## Overview

Faiss indexes grouped by vector family. Each family has its own index methods, a parameter dataclass per method, and a config class that builds them from a `method` + `parameters` section.

## Components

| Component | Description |
| --------- | ----------- |
| [`index.py`](index.py) | `Index`: base of the built indexes, with add, search, and save. |
| [float/](float/README.md) | Float32 vectors with a choice of metric. |
| [binary/](binary/README.md) | Packed binary vectors searched by Hamming distance. |
