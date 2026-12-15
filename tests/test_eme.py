"""Tests of eigenmode expansion (EME) and of mirror symmetry in the mode solver."""

import warnings

import numpy as np
import pytest
import scipy.linalg as sl

import elec438tools as et
from elec438tools import fde
from elec438tools.eme import EME


def strip(w, x=0.0):
    return [et.Layer(-np.inf, 0, "SiO2"), et.Rect(w, 0.22, x=x, y=0.11, material="Si")]


def small_eme(mirror=None):
    return EME(region_width=3, region_height=2, dx=0.03, center=(0, 0.11), mirror=mirror)


def test_same_waveguide_transmits_everything():
    eme = small_eme()
    eme.add_section(1.0, strip(0.5))
    eme.add_section(2.0, strip(0.5))
    r = eme.solve(1.55, num_modes=8, verbose=False)
    assert r.transmission() == pytest.approx(1.0, abs=1e-12)
    assert r.reflection() < 1e-20


def test_junction_reciprocal_and_power_conserving():
    eme = small_eme()
    eme.add_section(1.0, strip(0.45))
    eme.add_section(1.0, strip(0.8))
    r = eme.solve(1.55, num_modes=20, verbose=False)
    S = r.S
    assert np.abs(S["S12"] - S["S21"].T).max() < 1e-8          # reciprocity
    t, rf = r.mode_powers("TE0")
    assert t.sum() + rf.sum() == pytest.approx(1.0, abs=1e-9)   # all 20 modes propagate here
    assert 0.95 < r.transmission() < 1.0
    # the power overlap of the two TE0 modes is close to, but not the same as, the EME result
    a, b = r.port_modes[0]["TE0"], r.port_modes[1]["TE0"]
    assert abs(a.overlap(b) - r.transmission()) < 0.04


def test_length_sweep_matches_full_solve():
    eme = small_eme()
    eme.add_section(0.5, strip(0.45))
    s = eme.add_section(3.0, lambda u: strip(0.45 + 0.35 * u), num_cells=6)
    eme.add_section(0.5, strip(0.8))
    r = eme.solve(1.55, num_modes=10, verbose=False)
    T_sweep = r.length_sweep(s, [7.0])[0]
    eme.sections[s]["length"] = 7.0
    r7 = eme.solve(1.55, num_modes=10, verbose=False)
    assert T_sweep == pytest.approx(r7.transmission(), abs=1e-10)


def test_mirror_matches_full_solve():
    sim_e = et.ModeSolver(region_width=4, region_height=2.4, dx=0.02, center=(0, 0.11), background="SiO2",
                          mirror="even")
    sim_o = et.ModeSolver(region_width=4, region_height=2.4, dx=0.02, center=(0, 0.11), background="SiO2",
                          mirror="odd")
    sim_f = et.ModeSolver(region_width=4, region_height=2.4, dx=0.02, center=(0, 0.11), background="SiO2")
    for s in (sim_e, sim_o, sim_f):
        s.add(*strip(0.5))
    sim_e.axes
    sim_f._axes = sim_e._axes             # the same (mirror-symmetric) mesh for the full solve
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = sim_f.solve(1.55, 6)
        ev = sim_e.solve(1.55, 3)
        od = sim_o.solve(1.55, 3)
    for name, part in (("TE0", ev), ("TM0", od), ("TE1", od)):
        assert part[name].neff == pytest.approx(full[name].neff, abs=1e-9)
        assert full[name].overlap(part[name]) == pytest.approx(1.0, abs=1e-9)
    assert ev["TE0"].power == pytest.approx(full["TE0"].power, rel=1e-9)


def _all_slab_modes(t, dy=0.01, height=3.0):
    """Every TE mode of a slab (1D), from a dense eigen-solve, ordered by neff^2."""
    sim = et.ModeSolver(region_width=None, region_height=height, dx=dy, center=(0, 0.11), background="SiO2")
    sim.add(et.Layer(-np.inf, 0, "SiO2"), et.Layer(0, t, "Si"))
    ax, ay = sim.axes
    k0 = 2 * np.pi / 1.55
    eps = fde.averaged_eps(sim.structures, sim.background, 1.55, ax, ay, sim.subpixel)
    ops = fde.build_operators(ax, ay, *eps, k0)
    idx = np.flatnonzero(fde._kept_dofs(ax, ay))
    P = (ops["R"] @ ops["Q"]).toarray()[np.ix_(idx, idx)]
    vals, vecs = sl.eig(P)
    order = np.argsort(-vals.real)
    w1 = np.outer(ax.h, ay.w_int).ravel()
    out = []
    for m in order:
        neff = np.sqrt(complex(vals[m]))
        e = np.zeros(2 * ax.N * ay.N, complex)
        e[idx] = vecs[:, m]
        F = fde.fields_from_e(e, neff, ops, ax.N, ay.N)
        ex, hy = F["Ex"].ravel(), F["Hy"].ravel()
        if np.abs(ex).sum() < np.abs(F["Ey"]).sum():
            continue                       # TM: not excited by TE0 of a slab
        n = np.sqrt(np.sum(ex * hy * w1))
        out.append((ex / n, hy / n))
    return out, w1


def test_slab_junction_converges_to_complete_basis():
    """A slab thickness step: with the full mode basis every mode-matching formula is exact.
    Ours must approach that answer as modes are added."""
    from elec438tools.eme import _interface

    L, w1 = _all_slab_modes(0.22)
    R, _ = _all_slab_modes(0.40)

    class Cell:
        def __init__(self, modes, n):
            self.ex = np.array([m[0] for m in modes[:n]])
            self.hy = np.array([m[1] for m in modes[:n]])
            self.ey = self.hx = np.zeros_like(self.ex)
            self.w1, self.w2 = w1, w1

    exact = abs(_interface(Cell(L, len(L)), Cell(R, len(R)))[2][0, 0]) ** 2
    t40 = abs(_interface(Cell(L, 40), Cell(R, 40))[2][0, 0]) ** 2
    t25 = abs(_interface(Cell(L, 25), Cell(R, 25))[2][0, 0]) ** 2
    assert abs(t40 - exact) < 1e-3
    assert abs(t25 - exact) < 3e-3


def test_mmi_1x2_matches_published_design():
    """Sheng et al., IEEE Photonics J. 4, 2272 (2012): 220 nm SOI, SiO2 cladding, 3.6 um wide
    1x2 MMI with 1.2 um wide ports, about 11.5 um long, about 0.04 dB simulated excess loss."""
    W, wt = 3.6, 1.2

    def wg(*xs, width):
        return [et.Layer(-np.inf, 0, "SiO2")] + [et.Rect(width, 0.22, x=x, y=0.11, material="Si") for x in xs]

    eme = EME(region_width=6.0, region_height=2.0, dx=0.03, center=(0, 0.11), mirror="even")
    eme.refine_mesh(-3, 3, -0.06, 0.28, 0.02)
    eme.add_section(0.5, wg(0.0, width=wt))
    s = eme.add_section(11.5, wg(0.0, width=W))
    eme.add_section(0.5, wg(-W / 4, W / 4, width=wt))
    r = eme.solve(1.55, num_modes=40, verbose=False)
    Ls = np.linspace(9, 14, 501)
    T = r.length_sweep(s, Ls)
    assert 11.0 < Ls[np.argmax(T)] < 12.0
    assert -10 * np.log10(T.max()) < 0.1
