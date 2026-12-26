# tests

## Overview

Behavior and validation tests for `faiss_wrapper`.

## Components

| Component | Description |
| --------- | ----------- |
| [`test_index.py`](test_index.py) | Add, search, save, and load for every index method and metric, plus input validation. |
| [`test_parameters.py`](test_parameters.py) | Parameter registration, method configs, and parameter validation. |
| [`test_config_presets.py`](test_config_presets.py) | Every packaged preset builds and equals its method's defaults. |
| [`test_result.py`](test_result.py) | `SearchResult` and `BatchSearchResult` sorting, slicing, and validation. |
