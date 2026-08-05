"""Unit tests for catmof.featurization Zeo++ output parsers.

Importing catmof.featurization pulls in molSimplify (which requires openbabel
and is slow to import). Where that stack isn't installed, these tests skip
instead of erroring, so the rest of the suite still runs cleanly.
"""

import pytest

pytest.importorskip("openbabel", reason="molSimplify needs openbabel; run in the full catmof env")

from catmof.featurization import (  # noqa: E402  (import after importorskip guard)
    parse_pore_diameter_file,
    parse_surface_area_file,
    parse_pore_volume_file,
)


def test_parse_pore_diameter_file(tmp_path):
    f = tmp_path / "x_pd.txt"
    f.write_text("x.cif  12.5  4.3  12.5\n")
    data = parse_pore_diameter_file(str(f), {})
    assert data == {"Di": 12.5, "Df": 4.3, "Dif": 12.5}


def test_parse_pore_diameter_file_missing_leaves_data_untouched(tmp_path):
    # The parser swallows FileNotFoundError and returns data unchanged.
    data = parse_pore_diameter_file(str(tmp_path / "nope.txt"), {"Di": None})
    assert data == {"Di": None}


def test_parse_surface_area_file(tmp_path):
    f = tmp_path / "x_sa.txt"
    f.write_text("@ x.cif Unitcell_volume: 1000.0 ASA_m^2/cm^3: 250.0 ASA_m^2/g: 500.0\n")
    data = parse_surface_area_file(str(f), {})
    assert data["rho"] == 1000.0
    assert data["VSA"] == 250.0
    assert data["GSA"] == 500.0


def test_parse_pore_volume_file_computes_derived_fields(tmp_path):
    f = tmp_path / "x_pov.txt"
    f.write_text(
        "@ x.cif POAV_A^3: 10.0 PONAV_A^3: 5.0 POAV_cm^3/g: 0.1 PONAV_cm^3/g: 0.05 "
        "POAV_Volume_fraction: 0.30 PONAV_Volume_fraction: 0.10\n"
    )
    data = parse_pore_volume_file(str(f), {"rho": 2.0})
    assert data["POAV"] == 10.0
    assert data["VPOV"] == pytest.approx(0.40)        # 0.30 + 0.10
    assert data["GPOV"] == pytest.approx(0.40 / 2.0)  # VPOV / rho
