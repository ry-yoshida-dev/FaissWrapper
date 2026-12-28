"""Add, search, save, and load for every index method, plus input validation."""

from pathlib import Path
from typing import assert_type

import numpy as np
import pytest
from numpy.typing import NDArray

from faiss_wrapper import (
    BinaryFlatParameters,
    BinaryIndex,
    BinaryIndexMethod,
    BinaryIndexMethodConfig,
    BinaryVectorArray,
    FloatFlatParameters,
    FloatIndex,
    FloatIndexMethod,
    FloatIndexMethodConfig,
    FloatIVFPQParameters,
    FloatMetric,
    FloatVectorArray,
)

DATABASE_SIZE = 10_000
QUERY_COUNT = 2
FLOAT_DIMENSION = 32
BINARY_BIT_COUNT = 256
NEIGHBOR_COUNT = 2

METRIC_METHODS = [
    FloatIndexMethod.FLAT,
    FloatIndexMethod.IVF,
    FloatIndexMethod.HNSW,
]


def create_float_vectors(row_count: int, seed: int) -> FloatVectorArray:
    rng = np.random.default_rng(seed)
    return rng.random((row_count, FLOAT_DIMENSION), dtype=np.float32)


def create_binary_vectors(row_count: int, seed: int) -> BinaryVectorArray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(row_count, BINARY_BIT_COUNT // 8), dtype=np.uint8)


def metric_parameters(metric: FloatMetric) -> dict[str, object | None]:
    if metric is FloatMetric.LP:
        return {"metric": metric, "lp_exponent": 3.0}
    return {"metric": metric}


def float_configs() -> list[FloatIndexMethodConfig]:
    configs = [
        FloatIndexMethodConfig(method, metric_parameters(metric))
        for method in METRIC_METHODS
        for metric in FloatMetric
    ]
    configs += [
        FloatIndexMethodConfig(FloatIndexMethod.IVFPQ, {"metric": metric})
        for metric in (FloatMetric.L2, FloatMetric.INNER_PRODUCT)
    ]
    configs.append(FloatIndexMethodConfig(FloatIndexMethod.LSH))
    return configs


def config_id(config: FloatIndexMethodConfig | BinaryIndexMethodConfig) -> str:
    metric = config.parameters.get("metric")
    suffix = f"-{metric.value}" if isinstance(metric, FloatMetric) else ""
    return f"{config.method.value}{suffix}"


@pytest.mark.parametrize("config", float_configs(), ids=config_id)
def test_float_index_round_trip(config: FloatIndexMethodConfig, tmp_path: Path) -> None:
    index = config.build_index(dimension=FLOAT_DIMENSION)
    database = create_float_vectors(DATABASE_SIZE, seed=42)
    queries = create_float_vectors(QUERY_COUNT, seed=43)

    index.add(database)
    results = index.search_batch(queries, k=NEIGHBOR_COUNT)
    result = index.search_single(queries[0:1].reshape(-1), k=NEIGHBOR_COUNT)

    assert index.size == DATABASE_SIZE
    assert results.values.shape == (QUERY_COUNT, NEIGHBOR_COUNT)
    assert results.indices.shape == (QUERY_COUNT, NEIGHBOR_COUNT)
    assert len(result) == NEIGHBOR_COUNT

    path = tmp_path / "index.faiss"
    index.save(str(path))
    reloaded = FloatIndex.load(str(path))
    assert reloaded.is_larger_nearer == index.is_larger_nearer
    np.testing.assert_array_equal(
        reloaded.search_batch(queries, k=NEIGHBOR_COUNT).indices, results.indices
    )


@pytest.mark.parametrize(
    "config",
    [BinaryIndexMethodConfig(method) for method in BinaryIndexMethod],
    ids=config_id,
)
def test_binary_index_round_trip(
    config: BinaryIndexMethodConfig, tmp_path: Path
) -> None:
    index = config.build_index(dimension=BINARY_BIT_COUNT)
    database = create_binary_vectors(DATABASE_SIZE, seed=42)
    queries = create_binary_vectors(QUERY_COUNT, seed=43)

    index.add(database)
    results = index.search_batch(queries, k=NEIGHBOR_COUNT)
    result = index.search_single(queries[0:1].reshape(-1), k=NEIGHBOR_COUNT)

    assert index.dimension == BINARY_BIT_COUNT
    assert index.vector_width == BINARY_BIT_COUNT // 8
    assert not index.is_larger_nearer
    assert results.values.shape == (QUERY_COUNT, NEIGHBOR_COUNT)
    assert len(result) == NEIGHBOR_COUNT

    path = tmp_path / "index.faiss"
    index.save(str(path))
    reloaded = BinaryIndex.load(str(path))
    np.testing.assert_array_equal(
        reloaded.search_batch(queries, k=NEIGHBOR_COUNT).indices, results.indices
    )


def test_flat_l2_search_finds_exact_match() -> None:
    index = FloatFlatParameters().build_index(dimension=FLOAT_DIMENSION)
    database = create_float_vectors(100, seed=0)
    index.add(database)

    result = index.search_single(database[7:8].reshape(-1), k=3)

    assert result.nearest_index == 7
    assert result.nearest_value == pytest.approx(0.0)


def test_inner_product_results_are_largest_first() -> None:
    index = FloatFlatParameters(metric=FloatMetric.INNER_PRODUCT).build_index(
        dimension=FLOAT_DIMENSION
    )
    index.add(create_float_vectors(100, seed=0))

    result = index.search_single(create_float_vectors(1, seed=1).reshape(-1), k=5)

    assert index.is_larger_nearer
    assert np.all(np.diff(result.values) <= 0)


@pytest.mark.parametrize("lp_exponent", [0.5, 3.0])
@pytest.mark.parametrize(
    "config",
    [
        FloatIndexMethodConfig(FloatIndexMethod.FLAT),
        FloatIndexMethodConfig(
            FloatIndexMethod.IVF, {"cluster_count": 4, "probe_count": 4}
        ),
        FloatIndexMethodConfig(FloatIndexMethod.HNSW, {"search_candidate_count": 500}),
    ],
    ids=config_id,
)
def test_lp_search_matches_the_definition(
    config: FloatIndexMethodConfig, lp_exponent: float, tmp_path: Path
) -> None:
    index = FloatIndexMethodConfig(
        config.method,
        {**config.parameters, "metric": FloatMetric.LP, "lp_exponent": lp_exponent},
    ).build_index(dimension=FLOAT_DIMENSION)
    database = create_float_vectors(500, seed=0)
    queries = create_float_vectors(QUERY_COUNT, seed=1)
    distances = np.sum(
        np.abs(queries[:, np.newaxis] - database[np.newaxis]) ** lp_exponent, axis=2
    )
    expected = np.argsort(distances, axis=1)[:, :NEIGHBOR_COUNT]

    index.add(database)
    path = str(tmp_path / "index.faiss")
    index.save(path)

    for searched in (index, FloatIndex.load(path)):
        results = searched.search_batch(queries, k=NEIGHBOR_COUNT)
        np.testing.assert_array_equal(results.indices, expected)
        np.testing.assert_allclose(
            results.values, np.take_along_axis(distances, expected, axis=1), rtol=1e-4
        )


def test_binary_flat_search_finds_exact_match() -> None:
    index = BinaryFlatParameters().build_index(dimension=BINARY_BIT_COUNT)
    database = create_binary_vectors(100, seed=0)
    index.add(database)

    result = index.search_single(database[11:12].reshape(-1), k=1)

    assert result.nearest_index == 11
    assert result.nearest_value == 0


@pytest.mark.parametrize("dimension", [0, -8])
def test_non_positive_dimension_is_rejected(dimension: int) -> None:
    with pytest.raises(ValueError, match="dimension"):
        _ = FloatFlatParameters().build_index(dimension=dimension)


def test_binary_dimension_must_be_a_multiple_of_eight() -> None:
    with pytest.raises(ValueError, match="multiple of 8"):
        _ = BinaryFlatParameters().build_index(dimension=12)


def test_ivfpq_dimension_must_divide_by_subquantizers() -> None:
    with pytest.raises(ValueError, match="divisible"):
        _ = FloatIVFPQParameters(subquantizer_count=5).build_index(dimension=32)


def test_hash_bits_must_fit_the_dimension() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        _ = BinaryIndexMethodConfig(
            BinaryIndexMethod.MULTI_HASH, {"table_count": 4, "hash_bit_count": 4}
        ).build_index(dimension=8)


def test_search_batch_rejects_single_vector() -> None:
    index = FloatFlatParameters().build_index(dimension=FLOAT_DIMENSION)
    with pytest.raises(ValueError, match="search_single"):
        _ = index.search_batch(create_float_vectors(1, seed=0).reshape(-1))


def test_search_single_rejects_batch() -> None:
    index = FloatFlatParameters().build_index(dimension=FLOAT_DIMENSION)
    with pytest.raises(ValueError, match="search_batch"):
        _ = index.search_single(create_float_vectors(2, seed=0))


def test_add_rejects_wrong_dimension() -> None:
    index = FloatFlatParameters().build_index(dimension=FLOAT_DIMENSION)
    with pytest.raises(ValueError, match="shape"):
        index.add(np.zeros((3, FLOAT_DIMENSION + 1), dtype=np.float32))


def test_search_rejects_non_positive_k() -> None:
    index = FloatFlatParameters().build_index(dimension=FLOAT_DIMENSION)
    index.add(create_float_vectors(10, seed=0))
    with pytest.raises(ValueError, match="k must be"):
        _ = index.search_batch(create_float_vectors(1, seed=0), k=0)


def test_save_and_load_reject_path_without_faiss_extension(tmp_path: Path) -> None:
    index = FloatFlatParameters().build_index(dimension=FLOAT_DIMENSION)
    with pytest.raises(ValueError, match=".faiss"):
        index.save(str(tmp_path / "index.bin"))
    with pytest.raises(ValueError, match=".faiss"):
        _ = BinaryIndex.load(str(tmp_path / "index.bin"))


@pytest.mark.parametrize(
    "config",
    [
        FloatIndexMethodConfig(FloatIndexMethod.FLAT),
        BinaryIndexMethodConfig(BinaryIndexMethod.FLAT),
    ],
    ids=["float", "binary"],
)
class TestGpuAvailability:
    def test_unset_flag_follows_the_available_gpus(
        self,
        config: FloatIndexMethodConfig | BinaryIndexMethodConfig,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for gpu_count in (0, 1):
            monkeypatch.setattr("faiss.get_num_gpus", lambda count=gpu_count: count)
            index = config.build_index(dimension=BINARY_BIT_COUNT)
            assert index.is_gpu_enabled is (gpu_count > 0)

    def test_required_gpu_must_be_available(
        self,
        config: FloatIndexMethodConfig | BinaryIndexMethodConfig,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        path = str(tmp_path / "index.faiss")
        index = config.build_index(dimension=BINARY_BIT_COUNT, is_gpu_enabled=False)
        assert index.is_gpu_enabled is False
        index.save(path)
        monkeypatch.setattr("faiss.get_num_gpus", lambda: 0)
        with pytest.raises(ValueError, match="GPU is not available"):
            _ = config.build_index(dimension=BINARY_BIT_COUNT, is_gpu_enabled=True)
        with pytest.raises(ValueError, match="GPU is not available"):
            _ = type(index).load(path, is_gpu_enabled=True)


def test_binary_search_returns_integer_distances() -> None:
    index = BinaryFlatParameters().build_index(dimension=BINARY_BIT_COUNT)
    database = create_binary_vectors(100, seed=0)
    index.add(database)

    results = index.search_batch(database[:2], k=3)
    result = index.search_single(database[7:8].reshape(-1), k=3)

    _ = assert_type(results.values, NDArray[np.int32])
    _ = assert_type(result.values, NDArray[np.int32])
    assert results.values.dtype == np.int32
    assert result.values.dtype == np.int32
    assert result.filter_by_value(0.5).values.tolist() == [0]


def test_float_search_returns_float_distances() -> None:
    index = FloatFlatParameters().build_index(dimension=FLOAT_DIMENSION)
    database = create_float_vectors(100, seed=0)
    index.add(database)

    results = index.search_batch(database[:2], k=3)
    result = index.search_single(database[7:8].reshape(-1), k=3)

    _ = assert_type(results.values, NDArray[np.float32])
    _ = assert_type(result.values, NDArray[np.float32])
    assert results.values.dtype == np.float32
    assert result.values.dtype == np.float32
