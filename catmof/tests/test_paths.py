"""Unit tests for catmof.paths config/path resolution."""

import yaml

from catmof.paths import get_config, get_paths, get_sbu_input_csv


def test_get_config_returns_empty_without_env(monkeypatch):
    monkeypatch.delenv("CATMOF_CONFIG", raising=False)
    assert get_config() == {}


def test_get_config_loads_yaml(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({"metals": ["Fe"], "lse_cutoff": 0.1}))
    monkeypatch.setenv("CATMOF_CONFIG", str(cfg))
    assert get_config()["lse_cutoff"] == 0.1


def test_get_paths_defaults(monkeypatch):
    monkeypatch.delenv("CATMOF_CONFIG", raising=False)
    p = get_paths()
    assert p.base_dir == "data"
    assert p.featurization_dir == "data/featurization"
    assert p.metal_filtered_cifs_csv == "data/metal_filtered_cifs.csv"


def test_get_paths_respects_config_base_dir(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({"paths": {"base_dir": "/tmp/run1"}}))
    monkeypatch.setenv("CATMOF_CONFIG", str(cfg))
    p = get_paths()
    assert p.base_dir == "/tmp/run1"
    assert p.featurization_dir == "/tmp/run1/featurization"


def test_get_sbu_input_csv_switches_on_env(monkeypatch):
    monkeypatch.delenv("CATMOF_CONFIG", raising=False)
    monkeypatch.setenv("CATMOF_SBU_INPUT", "stable_mofs_unique_mc")
    assert get_sbu_input_csv() == get_paths().stable_mofs_unique_mc_csv

    monkeypatch.delenv("CATMOF_SBU_INPUT", raising=False)
    assert get_sbu_input_csv() == get_paths().stable_uniq_no_catalysis_csv
