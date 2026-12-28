"""Parameter validation and method configs of the float and binary index methods."""

from collections.abc import Callable
from typing import cast

import pytest
from dataclass_initializer import DataclassInitializer

from faiss_wrapper import (
    BinaryHashParameters,
    BinaryHNSWParameters,
    BinaryIndexMethod,
    BinaryIndexMethodConfig,
    BinaryIndexParameters,
    BinaryIVFParameters,
    BinaryMultiHashParameters,
    FloatFlatParameters,
    FloatHNSWParameters,
    FloatIndexMethod,
    FloatIndexMethodConfig,
    FloatIndexParameters,
    FloatIVFParameters,
    FloatIVFPQParameters,
    FloatLSHParameters,
    FloatMetric,
)


def test_every_float_method_has_parameters() -> None:
    for method in FloatIndexMethod:
        assert FloatIndexParameters.type_of(method).method is method


def test_every_binary_method_has_parameters() -> None:
    for method in BinaryIndexMethod:
        assert BinaryIndexParameters.type_of(method).method is method


def test_missing_parameters_take_the_defaults() -> None:
    config = DataclassInitializer.build(FloatIndexMethodConfig, {"method": "HNSW"})
    assert config.build_parameters() == FloatHNSWParameters()


def test_configs_with_equal_parameters_are_equal() -> None:
    assert FloatIndexMethodConfig(
        FloatIndexMethod.IVF, {"cluster_count": 100}
    ) == FloatIndexMethodConfig(FloatIndexMethod.IVF)
    assert BinaryIndexMethodConfig(
        BinaryIndexMethod.HASH, {"hash_bit_count": 16}
    ) != BinaryIndexMethodConfig(BinaryIndexMethod.HASH)


def test_invalid_parameters_are_rejected_by_the_config() -> None:
    with pytest.raises(ValueError):
        _ = FloatIndexMethodConfig(FloatIndexMethod.IVF, {"cluster_count": 0})
    with pytest.raises(ValueError):
        _ = BinaryIndexMethodConfig(BinaryIndexMethod.FLAT, {"unknown": 1})


@pytest.mark.parametrize(
    "build",
    [
        lambda: FloatIVFParameters(cluster_count=0),
        lambda: FloatIVFParameters(probe_count=0),
        lambda: FloatIVFPQParameters(subquantizer_count=0),
        lambda: FloatIVFPQParameters(bits_per_subquantizer=0),
        lambda: FloatHNSWParameters(neighbor_count=0),
        lambda: FloatHNSWParameters(search_candidate_count=0),
        lambda: FloatHNSWParameters(construction_candidate_count=0),
        lambda: FloatLSHParameters(hash_bit_count=0),
        lambda: BinaryIVFParameters(cluster_count=0),
        lambda: BinaryIVFParameters(probe_count=0),
        lambda: BinaryHNSWParameters(neighbor_count=0),
        lambda: BinaryHashParameters(hash_bit_count=0),
        lambda: BinaryMultiHashParameters(table_count=0),
        lambda: BinaryMultiHashParameters(hash_bit_count=0),
    ],
)
def test_non_positive_counts_are_rejected(build: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        _ = build()


def test_ivfpq_rejects_unsupported_metrics() -> None:
    with pytest.raises(ValueError, match="IVFPQ"):
        _ = FloatIVFPQParameters(metric=FloatMetric.L1)


@pytest.mark.parametrize(
    "parameters_type", [FloatFlatParameters, FloatIVFParameters, FloatHNSWParameters]
)
def test_lp_exponent_is_given_exactly_for_lp(
    parameters_type: type[
        FloatFlatParameters | FloatIVFParameters | FloatHNSWParameters
    ],
) -> None:
    with pytest.raises(ValueError, match="requires lp_exponent"):
        _ = parameters_type(metric=FloatMetric.LP)
    with pytest.raises(ValueError, match="only to the lp metric"):
        _ = parameters_type(metric=FloatMetric.L2, lp_exponent=3.0)
    for lp_exponent in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="lp_exponent"):
            _ = parameters_type(metric=FloatMetric.LP, lp_exponent=lp_exponent)


def test_runtime_types_are_checked() -> None:
    with pytest.raises(TypeError):
        _ = FloatFlatParameters(metric=cast(FloatMetric, cast(object, "l2")))
    with pytest.raises(TypeError):
        _ = FloatIVFParameters(cluster_count=cast(int, 1.5))
    with pytest.raises(TypeError):
        _ = FloatLSHParameters(is_data_rotated=cast(bool, cast(object, 1)))
