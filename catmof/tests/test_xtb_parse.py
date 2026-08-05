"""Unit tests for xTB log parsing.

Importing xtb_parse triggers density_fitting/__init__ (-> molden_io -> molSimplify
-> openbabel), so skip cleanly where that stack is unavailable.
"""

import pytest

pytest.importorskip("openbabel", reason="density_fitting import chain needs molSimplify/openbabel")

from catmof.sbu_quantum_ml.density_fitting.xtb_parse import (  # noqa: E402
    parse_finished_xtb_case,
    parse_xtb_root_to_dataframe,
)


def _write_case(case_dir):
    """Create one SBU directory with minimal xTB log files."""
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "job_spinpol_Ecorr.out").write_text(
        "| TOTAL ENERGY -10.123456 Eh |\n"
    )
    (case_dir / "job_SP.out").write_text(
        "\n".join([
            "| HOMO-LUMO GAP 1.234 eV |",
            "molecular dipole:",
            "   x y z filler",
            "   q only line",
            "full: 0.1 0.2 0.3 0.99",  # dipole line: 5 tokens, value = last
        ])
    )
    (case_dir / "job_vipea.out").write_text(
        "delta SCC IP (eV): 6.5\ndelta SCC EA (eV): 1.5\n"
    )
    (case_dir / "job_vomega.out").write_text(
        "Global electrophilicity index (eV): 1.1\n"
    )


def test_parse_finished_xtb_case(tmp_path):
    case = tmp_path / "SBU_A"
    _write_case(case)

    out = parse_finished_xtb_case(case)

    assert out["sbu"] == "SBU_A"
    assert out["Final energy (Eh)"] == pytest.approx(-10.123456)  # float()-parsed
    assert out["HOMO-LUMO gap (eV)"] == pytest.approx(1.234)
    assert out["Dipole moment (Debye)"] == "0.99"   # kept as string
    assert out["Vertical IP (eV)"] == "6.5"
    assert out["Vertical EA (eV)"] == "1.5"
    assert out["Global Electrophilicity Index (eV)"] == "1.1"


def test_parse_finished_xtb_case_missing_files_yield_none(tmp_path):
    case = tmp_path / "SBU_EMPTY"
    case.mkdir()
    out = parse_finished_xtb_case(case)
    assert out["sbu"] == "SBU_EMPTY"
    assert out["Final energy (Eh)"] is None
    assert out["HOMO-LUMO gap (eV)"] is None


def test_parse_xtb_root_to_dataframe(tmp_path):
    _write_case(tmp_path / "SBU_A")
    _write_case(tmp_path / "SBU_B")
    (tmp_path / "not_a_dir.txt").write_text("ignore me")

    df = parse_xtb_root_to_dataframe(tmp_path)

    assert list(df["sbu"]) == ["SBU_A", "SBU_B"]  # sorted, dirs only
    assert len(df) == 2
