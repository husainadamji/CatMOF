"""Unit tests for catmof.screen_by_metal.get_specific_metal_mofs.

screen_by_metal imports molSimplify (needs openbabel); skip where unavailable.
"""

import pandas as pd
import pytest

pytest.importorskip("openbabel", reason="screen_by_metal imports molSimplify/openbabel")

from catmof.screen_by_metal import get_specific_metal_mofs  # noqa: E402


def test_get_specific_metal_mofs_filters_by_desired_metal(tmp_path):
    out = tmp_path / "filtered.csv"
    cifs = ["a", "b", "c"]
    mof_paths = ["pa", "pb", "pc"]
    mof_metals = [["Fe", "O"], ["Cu"], ["Fe"]]

    f_cifs, f_paths, f_metals = get_specific_metal_mofs(["Fe"], cifs, mof_paths, mof_metals, str(out))

    assert f_cifs == ["a", "c"]
    assert f_paths == ["pa", "pc"]
    # Written CSV matches the returned selection.
    written = pd.read_csv(out)
    assert list(written["cif"]) == ["a", "c"]


def test_get_specific_metal_mofs_matches_any_desired_metal(tmp_path):
    out = tmp_path / "filtered.csv"
    cifs = ["a", "b"]
    mof_metals = [["Cu"], ["Zn"]]

    f_cifs, _, _ = get_specific_metal_mofs(["Fe", "Cu"], cifs, ["pa", "pb"], mof_metals, str(out))

    assert f_cifs == ["a"]


def test_get_specific_metal_mofs_no_match_returns_empty(tmp_path):
    out = tmp_path / "filtered.csv"
    f_cifs, _, _ = get_specific_metal_mofs(["Ni"], ["a"], ["pa"], [["Fe"]], str(out))
    assert f_cifs == []
