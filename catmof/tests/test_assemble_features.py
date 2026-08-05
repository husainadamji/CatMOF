"""Unit tests for irrep parsing/padding in assemble_features.

Importing this module triggers density_fitting/__init__, which imports molden_io
(-> molSimplify -> openbabel). Skip cleanly where that stack is unavailable.
"""

import pytest

pytest.importorskip("openbabel", reason="density_fitting import chain needs molSimplify/openbabel")

from catmof.sbu_quantum_ml.density_fitting.assemble_features import (  # noqa: E402
    _parse_irreps,
    _pad_coeffs,
)


def test_parse_irreps_extracts_counts_per_l():
    assert _parse_irreps("3x0e+2x1o+1x2e") == {0: 3, 1: 2, 2: 1}


def test_parse_irreps_empty_string():
    assert _parse_irreps("") == {}


def test_pad_coeffs_no_padding_needed():
    # l=0 (1 value) + l=1 (3 values); irreps already matches longest.
    coeffs = [1.0, 2.0, 3.0, 4.0]
    assert _pad_coeffs(coeffs, "1x0e+1x1o", "1x0e+1x1o") == [1.0, 2.0, 3.0, 4.0]


def test_pad_coeffs_pads_missing_l_with_zeros():
    # irreps has only l=0; longest also expects an l=1 block (3 zeros appended).
    assert _pad_coeffs([1.0], "1x0e", "1x0e+1x1o") == [1.0, 0.0, 0.0, 0.0]


def test_pad_coeffs_pads_missing_count_within_l():
    # longest wants 2x l=0 (2 values); irreps supplies 1 -> one zero padded.
    assert _pad_coeffs([5.0], "1x0e", "2x0e") == [5.0, 0.0]
