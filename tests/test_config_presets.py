"""Every packaged preset builds its method config and equals the method's defaults."""

from importlib.resources import files
from importlib.resources.abc import Traversable

import pytest
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from faiss_wrapper import (
    BinaryIndexMethod,
    BinaryIndexMethodConfig,
    FloatIndexMethod,
    FloatIndexMethodConfig,
)

CONFIG: Traversable = files("faiss_wrapper") / "config"


def handler(preset: Traversable) -> DictConfigHandler:
    cfg = OmegaConf.create({"index": OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


def presets(family: str) -> dict[str, Traversable]:
    return {
        entry.name.removesuffix(".yaml"): entry
        for entry in (CONFIG / family).iterdir()
        if entry.name.endswith(".yaml")
    }


@pytest.mark.parametrize("method", list(FloatIndexMethod), ids=str)
def test_float_preset_equals_the_defaults(method: FloatIndexMethod) -> None:
    config = handler(presets("float")[method.name.lower()]).build_dataclass(
        FloatIndexMethodConfig, "index"
    )
    assert config.method is method
    assert (
        config.build_parameters() == FloatIndexMethodConfig(method).build_parameters()
    )
    assert set(config.parameters) == set(
        vars(FloatIndexMethodConfig(method).build_parameters())
    )


@pytest.mark.parametrize("method", list(BinaryIndexMethod), ids=str)
def test_binary_preset_equals_the_defaults(method: BinaryIndexMethod) -> None:
    config = handler(presets("binary")[method.name.lower()]).build_dataclass(
        BinaryIndexMethodConfig, "index"
    )
    assert config.method is method
    assert (
        config.build_parameters() == BinaryIndexMethodConfig(method).build_parameters()
    )
    assert set(config.parameters) == set(
        vars(BinaryIndexMethodConfig(method).build_parameters())
    )


def test_every_preset_names_a_method() -> None:
    assert len(presets("float")) == len(FloatIndexMethod)
    assert len(presets("binary")) == len(BinaryIndexMethod)
