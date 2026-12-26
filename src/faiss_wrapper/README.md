# faiss_wrapper

## Overview

Typed wrapper around [FAISS](https://github.com/facebookresearch/faiss): index methods configured by parameter dataclasses, built indexes with add, search, save, and load, and nearest-first search results.

## Components

| Component | Description |
| --------- | ----------- |
| [indexes/](indexes/README.md) | Float and binary indexes, their methods, parameters, and method configs. |
| [config/](config/README.md) | YAML presets of every method's default parameters. |
| [result/](result/README.md) | `SearchResult` and `BatchSearchResult`, sorted nearest-first. |
| [`types.py`](types.py) | NumPy vector array type aliases. |
