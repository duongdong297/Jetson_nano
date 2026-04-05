# test_config.py
# Purpose: Tests for src/common/config.py

import pytest
import yaml
import os


def make_yaml(path, content):
    with open(path, "w") as f:
        yaml.dump(content, f)


class TestLoadConfig:
    def test_loads_valid_yaml(self, tmp_path):
        cfg_path = str(tmp_path / "deploy.yaml")
        make_yaml(cfg_path, {"model": {"batch_size": 1}, "paths": {"engine_path": "x"}})

        from src.common.config import load_config
        config = load_config(cfg_path)

        assert isinstance(config, dict)

    def test_returns_correct_values(self, tmp_path):
        cfg_path = str(tmp_path / "deploy.yaml")
        data = {"model": {"batch_size": 4, "precision": "fp16"}}
        make_yaml(cfg_path, data)

        from src.common.config import load_config
        config = load_config(cfg_path)

        assert config["model"]["batch_size"] == 4
        assert config["model"]["precision"] == "fp16"

    def test_raises_on_missing_file(self):
        from src.common.config import load_config

        with pytest.raises(FileNotFoundError):
            load_config("no/such/config.yaml")

    def test_nested_keys_accessible(self, tmp_path):
        cfg_path = str(tmp_path / "deploy.yaml")
        make_yaml(cfg_path, {"paths": {"engine_path": "models/engine/model.engine"}})

        from src.common.config import load_config
        config = load_config(cfg_path)

        assert "engine_path" in config["paths"]
