# config

## Overview

YAML presets holding every parameter at its default, one folder per vector family in [indexes/](../indexes/README.md) with one preset per index method, named after its parameter module. Each preset names the method and its parameters and builds `FloatIndexMethodConfig` or `BinaryIndexMethodConfig`. The dimension comes from the vectors, so it is passed to `build_index`. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [float/](./float) | One per `FloatIndexMethod` |
| [binary/](./binary) | One per `BinaryIndexMethod` |

## Examples

```yaml
index:
  method: HNSW
  parameters:
    metric: inner_product
    search_candidate_count: 128
```

```python
config = DictConfigHandler(cfg).build_dataclass(FloatIndexMethodConfig, "index")
index = config.build_index(dimension=embeddings.shape[1])
```
