"""Unit tests for pure helpers in catmof.sbu_analysis.

sbu_analysis pulls in molSimplify (needs openbabel) and uses bare imports that
rely on the catmof dir being on sys.path (handled in conftest.py). Skip where
openbabel is unavailable.
"""

import pytest

pytest.importorskip("openbabel", reason="sbu_analysis imports molSimplify/openbabel")

from catmof.sbu_analysis import (  # noqa: E402
    read_net,
    compute_geometry_index,
    compute_fsr,
)


# read_net

def test_read_net_with_header(tmp_path):
    f = tmp_path / "sbu.net"
    f.write_text("#,Fe,O\n0,1\n1,0\n")
    atom_list, graph = read_net(str(f))
    assert atom_list == ["Fe", "O"]
    assert graph.tolist() == [[0, 1], [1, 0]]


def test_read_net_without_header(tmp_path):
    f = tmp_path / "sbu.net"
    f.write_text("0,1\n1,0\n")
    graph = read_net(str(f), skip_first_line=False)
    assert graph.tolist() == [[0, 1], [1, 0]]


# compute_geometry_index (tau4 / tau5 from the two largest coordination angles)

def test_compute_geometry_index_cn5():
    # tau5 = (largest - second_largest) / 60
    tau = compute_geometry_index(5, [90.0, 120.0, 170.0, 175.0])
    assert tau == pytest.approx((175.0 - 170.0) / 60)


def test_compute_geometry_index_cn4():
    angles = [100.0, 105.0, 110.0, 115.0]
    tau = compute_geometry_index(4, angles)
    expected = ((115.0 - 110.0) / (360 - 109.5)) + ((180 - 115.0) / (180 - 109.5))
    assert tau == pytest.approx(expected)


# compute_fsr (works on any object exposing getAtomCoords / getAtom().symbol())

class _FakeAtom:
    def __init__(self, sym):
        self._sym = sym

    def symbol(self):
        return self._sym


class _FakeMol:
    def __init__(self, coords, syms):
        self._coords = coords
        self._syms = syms

    def getAtomCoords(self, i):
        return self._coords[i]

    def getAtom(self, i):
        return _FakeAtom(self._syms[i])


_RADII = [{"symbol": "Fe", "metallic_radius": 1.26}]


def test_compute_fsr_detects_metal_metal_bond():
    mol = _FakeMol([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]], ["Fe", "Fe"])
    combs, distances, fsrs, mm_bond = compute_fsr(mol, [0, 1], _RADII)
    assert combs == [(0, 1)]
    assert distances[0] == pytest.approx(2.0)
    assert fsrs[0] == pytest.approx(2.0 / (1.26 + 1.26))
    assert mm_bond is True   # 0.79 < 1.1 cutoff


def test_compute_fsr_no_bond_when_far():
    mol = _FakeMol([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0]], ["Fe", "Fe"])
    _, distances, fsrs, mm_bond = compute_fsr(mol, [0, 1], _RADII)
    assert distances[0] == pytest.approx(5.0)
    assert mm_bond is False  # 1.98 > 1.1 cutoff
