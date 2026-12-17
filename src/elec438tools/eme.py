"""Eigenmode expansion (EME): light through a structure whose cross-section changes along z.

The device is cut into cells along z. Each cell has a constant cross-section (taken at the cell's
middle), whose modes are found with the mode solver. At every boundary between two cells the
modes are matched (the transverse E and H fields are continuous), which gives the interface
scattering matrix. Inside a cell each mode only picks up the phase exp(i beta L). Cascading all
of these gives the scattering matrix of the whole device, between the modes of the first cell
(port 1, left) and of the last cell (port 2, right).

Every cell is solved on the same mesh, so the overlaps between cells are plain sums.

    eme = et.EME(region_width=6, region_height=2.4, center=(0, 0.11), background="SiO2")
    eme.add_section(1.0, strip(0.45))                      # input waveguide, 1 cell
    eme.add_section(10.0, lambda u: strip(0.45 + 0.35*u), num_cells=20)   # linear taper
    eme.add_section(1.0, strip(0.80))                      # output waveguide
    res = eme.solve(wavelength=1.55, num_modes=25)
    res.transmission("TE0", "TE0")                         # |S21|^2, TE0 in -> TE0 out
    res.length_sweep(1, np.linspace(1, 40, 40))            # vary section 1 length, no new solves
"""

from __future__ import annotations

import time
import warnings
from typing import Callable, Sequence

import numpy as np

from .geometry import Shape
from .results import ModeSet
from .solver import ModeSolver


class EME:
    """A device made of sections along z, each split into cells, all on one cross-section mesh.

    Parameters (as for ModeSolver)
    ----------
    region_width, region_height : size of the cross-section solver region (um).
    dx, dy : mesh cell size (um). Refine locally with refine_mesh().
    center : (x, y) of the centre of the region (um).
    background : the cladding material.
    subpixel : sub-samples per mesh-cell edge for averaging the permittivity. The mesh does not
        move with the geometry (it is shared by all cells), so interfaces fall inside mesh cells
        and are averaged; the default 8 resolves small width changes from cell to cell.
    mirror : None, "even" or "odd", as for ModeSolver. For a device symmetric about x = center[0]
        fed by a symmetric mode (TE0: "even"), only modes of that class can be excited, so the
        others are left out: each cell solves about twice as fast and the same number of modes
        reaches much higher order.
    """

    def __init__(self, region_width: float, region_height: float, dx: float = 0.02, dy: float | None = None,
                 center: tuple[float, float] = (0.0, 0.0), background="SiO2", subpixel: int = 8,
                 mirror: str | None = None):
        self._kw = dict(region_width=region_width, region_height=region_height, dx=dx, dy=dy,
                        center=center, background=background, subpixel=subpixel, mirror=mirror)
        self._refine: list[tuple] = []
        self.sections: list[dict] = []

    # --- setup ---------------------------------------------------------------------
    def refine_mesh(self, x_min: float, x_max: float, y_min: float, y_max: float,
                    dx: float, dy: float | None = None):
        """Finer mesh inside a box, as ModeSolver.refine_mesh (applies to every cell)."""
        self._refine.append((x_min, x_max, y_min, y_max, dx, dy))

    def add_section(self, length: float, structures, num_cells: int = 1, name: str = ""):
        """Append a section of the given length (um) at the right end of the device.

        structures : a list of shapes (a constant cross-section), or a function f(u) that returns
            the list of shapes at relative position u along the section (u = 0 at its left end,
            u = 1 at its right end). Cell k of N is solved at u = (k + 0.5) / N.
        num_cells : number of cells the section is cut into (1 for a constant cross-section).
        Returns the section's index, used by length_sweep().
        """
        if length < 0:
            raise ValueError("length must be >= 0 (um).")
        if num_cells < 1:
            raise ValueError("num_cells must be >= 1.")
        if not callable(structures):
            shapes = list(structures)
            for s in shapes:
                if not isinstance(s, Shape):
                    raise TypeError(f"structures must be shapes, got {type(s).__name__}.")
            if num_cells != 1:
                num_cells = 1  # a constant cross-section needs one cell; more change nothing
        self.sections.append(dict(length=float(length), structures=structures, num_cells=int(num_cells),
                                  name=name or f"section {len(self.sections)}"))
        return len(self.sections) - 1

    def set_length(self, section: int, length: float):
        """Change the length (um) of one section, e.g. before plot_layout(). A result already solved
        keeps its own lengths; use EMEResult.length_sweep to vary a length without solving again."""
        if length < 0:
            raise ValueError("length must be >= 0 (um).")
        self.sections[section]["length"] = float(length)

    def cell_structures(self, section: int, k: int) -> list:
        sec = self.sections[section]
        f = sec["structures"]
        if callable(f):
            return list(f((k + 0.5) / sec["num_cells"]))
        return list(f)

    def solver(self, structures: Sequence[Shape]) -> ModeSolver:
        """A ModeSolver for one cross-section, on the mesh shared by every cell."""
        sim = ModeSolver(**self._kw)
        for r in self._refine:
            sim.refine_mesh(*r)
        axes = sim.axes            # mesh of the empty region: the same for every cell
        half = sim._axes_half
        sim.add(*structures)
        sim._axes, sim._axes_half = axes, half
        return sim

    @property
    def num_cells(self) -> int:
        return sum(s["num_cells"] for s in self.sections)

    @property
    def length(self) -> float:
        return sum(s["length"] for s in self.sections)

    def plot_layout(self, y: float = 0.11, wavelength: float = 1.55, ax=None, cells_per_section: int | None = None):
        """Top-down view: the refractive index in the plane at height y, along z, as the cells
        see it (each cell drawn with the cross-section at its middle)."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 3))
        z0 = 0.0
        sim0 = self.solver([])
        x = sim0.x
        iy = int(np.argmin(abs(sim0.y - y)))
        for si, sec in enumerate(self.sections):
            N = sec["num_cells"] if cells_per_section is None else (cells_per_section if callable(sec["structures"]) else 1)
            dz = sec["length"] / N
            for k in range(N):
                if callable(sec["structures"]):
                    shapes = list(sec["structures"]((k + 0.5) / N))
                else:
                    shapes = list(sec["structures"])
                n = self.solver(shapes).index(wavelength).real[:, iy]
                ax.pcolormesh([z0 + k * dz, z0 + (k + 1) * dz], _edges(x), n[:, None], cmap="turbo",
                              vmin=1.0, vmax=3.5, shading="flat")
            z0 += sec["length"]
            if si < len(self.sections) - 1:
                ax.axvline(z0, color="w", lw=0.6, ls=":")
        ax.set_xlabel("z (um)")
        ax.set_ylabel("x (um)")
        ax.set_title(f"index at y = {y} um")
        ax.figure.tight_layout()
        return ax

    # --- solving -------------------------------------------------------------------
    def solve(self, wavelength: float = 1.55, num_modes: int = 25, verbose: bool = True) -> "EMEResult":
        """Find num_modes modes in every cell and the scattering matrix of each interface.

        Use enough modes that the result no longer changes when you add more (about 25 for a
        silicon taper), and enough cells per varying section that it no longer changes when
        you add more cells: test both.
        """
        if not self.sections:
            raise ValueError("Add sections first (add_section).")
        cells = []          # (section, length fraction of the section, betas)
        interfaces = []     # S-matrix blocks between consecutive cells
        port_modes = [None, None]
        prev = None
        prev_key = None
        t0 = time.time()
        total = self.num_cells
        done = 0
        for si, sec in enumerate(self.sections):
            N = sec["num_cells"]
            for k in range(N):
                shapes = self.cell_structures(si, k)
                key = _key(shapes)
                if key == prev_key:      # same cross-section as the cell before: reuse its modes
                    cur = prev
                else:
                    sim = self.solver(shapes)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        ms = sim.solve(wavelength=wavelength, num_modes=num_modes)
                    ms = _drop_complex(ms, sim, wavelength)
                    cur = _CellModes(ms, sim)
                    if port_modes[0] is None:
                        port_modes[0] = ms
                    port_modes[1] = ms
                if prev is not None:
                    interfaces.append(None if cur is prev else _interface(prev, cur))
                cells.append(dict(section=si, fraction=1.0 / N, beta=cur.beta))
                prev, prev_key = cur, key
                done += 1
                if verbose:
                    el = time.time() - t0
                    print(f"\rcell {done}/{total}  ({el:.0f} s elapsed, ~{el / done * (total - done):.0f} s left)",
                          end="", flush=True)
        if verbose:
            print()
        return EMEResult(self, wavelength, cells, interfaces, port_modes)


def _drop_complex(ms, sim, wavelength):
    """Leave out modes whose neff^2 is complex in a lossless cross-section. They come in conjugate
    pairs deep in the evanescent part of the spectrum, carry no power, and make the mode matching
    lose its power conservation."""
    eps = [sim.background.eps(wavelength)] + [s.material.eps(wavelength) for s in sim.structures]
    if any(abs(np.imag(e)) > 0 for e in eps):
        return ms
    n2 = ms.neff ** 2
    keep = abs(n2.imag) <= 1e-6 * np.maximum(1.0, abs(n2))
    if keep.all():
        return ms
    out = ModeSet([m for m, k in zip(ms, keep) if k], ms.wavelength, mirror=ms.mirror)
    for m, old in zip(out, [m for m, k in zip(ms, keep) if k]):
        m.name = old.name
    return out


class _CellModes:
    """Transverse Yee fields of one cell's modes, normalised so that integral (E x H).z = 1
    (no complex conjugate: the modes are then orthonormal in the sense mode matching needs)."""

    def __init__(self, ms, sim):
        ax, ay = sim.axes
        self.w1 = np.outer(ax.h, ay.w_int).ravel()      # Ex, Hy points
        self.w2 = np.outer(ax.w_int, ay.h).ravel()      # Ey, Hx points
        neff = np.array([m.neff for m in ms])
        neff = np.where(neff.imag < 0, -neff, neff)     # decaying in +z: Im(neff) >= 0
        self.beta = 2 * np.pi / ms.wavelength * neff
        ex = np.array([m._yee["Ex"].ravel() for m in ms])
        ey = np.array([m._yee["Ey"].ravel() for m in ms])
        hx = np.array([m._yee["Hx"].ravel() for m in ms])
        hy = np.array([m._yee["Hy"].ravel() for m in ms])
        norm = np.sqrt(np.sum(ex * hy * self.w1 - ey * hx * self.w2, axis=1))
        s = 1 / norm[:, None]
        self.ex, self.ey, self.hx, self.hy = ex * s, ey * s, hx * s, hy * s


def _overlaps(a: _CellModes, b: _CellModes):
    """O[i, j] = integral (E_a,i x H_b,j) . z"""
    return (a.ex * a.w1) @ b.hy.T - (a.ey * a.w2) @ b.hx.T


def _interface(L: _CellModes, R: _CellModes):
    """Scattering matrix of the interface between cell L (left) and cell R (right).

    Light incident from the left in mode k: left field = a_k + sum_i r_ik a_i(backward),
    right field = sum_j t_jk b_j. With O[i, j] = <E_L,i, H_R,j>:
      continuity of transverse E, tested with the right modes' H:  t = O^T (1 + r)
      continuity of transverse H, tested with the left modes' E:   1 - r = O t
    so r = (1 + O O^T)^-1 (1 - O O^T) and t = 2 O^T (1 + O O^T)^-1, and likewise from the right.
    Using the one overlap matrix O for both makes the result reciprocal (S12 = S21^T) and, for
    lossless propagating modes, power conserving for any number of modes, which keeps errors from
    adding up over many cells (tested against the full mode basis: see tests/test_eme.py)."""
    O = _overlaps(L, R)
    I_L, I_R = np.eye(O.shape[0]), np.eye(O.shape[1])
    A = O @ O.T
    B = O.T @ O
    S11 = np.linalg.solve(I_L + A, I_L - A)
    S21 = 2 * np.linalg.solve(I_L + A, O).T          # 2 O^T (1 + O O^T)^-1, as (1 + A) is symmetric
    S22 = np.linalg.solve(I_R + B, B - I_R)
    S12 = 2 * O @ np.linalg.inv(I_R + B)
    return S11, S12, S21, S22


def _star(A, B):
    """Redheffer star product: A on the left, B on the right."""
    A11, A12, A21, A22 = A
    B11, B12, B21, B22 = B
    I = np.eye(A22.shape[0])
    X = np.linalg.solve(I - B11 @ A22, np.hstack([B11 @ A21, B12]))
    Y = np.linalg.solve(I - A22 @ B11, np.hstack([A21, A22 @ B12]))
    n_in = A21.shape[1]
    S11 = A11 + A12 @ X[:, :n_in]
    S12 = A12 @ X[:, n_in:]
    S21 = B21 @ Y[:, :n_in]
    S22 = B22 + B21 @ Y[:, n_in:]
    return S11, S12, S21, S22


def _propagation(beta, L):
    n = len(beta)
    D = np.diag(np.exp(1j * beta * L))
    Z = np.zeros((n, n), complex)
    return Z, D, D, Z.copy()


class EMEResult:
    """Scattering matrix of the device between the modes of its first and last cells.

    port_modes[0] (left, port 1) and port_modes[1] (right, port 2) are ModeSets; use their mode
    names or indices to pick modes. S21[j, i] is the amplitude in right mode j for unit power
    in left mode i; S11 is the reflection back into the left modes.
    """

    def __init__(self, eme: EME, wavelength, cells, interfaces, port_modes):
        self.eme = eme
        self.wavelength = wavelength
        self._cells = cells
        self._interfaces = interfaces
        self.port_modes = port_modes
        self.lengths = [s["length"] for s in eme.sections]
        self.S = self._cascade(self.lengths)

    def _cascade(self, lengths):
        S = None
        for c, cell in enumerate(self._cells):
            P = _propagation(cell["beta"], lengths[cell["section"]] * cell["fraction"])
            if S is None:
                S = P
            else:
                if self._interfaces[c - 1] is not None:
                    S = _star(S, self._interfaces[c - 1])
                S = _star(S, P)
        return dict(S11=S[0], S12=S[1], S21=S[2], S22=S[3])

    def _index(self, port, mode):
        ms = self.port_modes[port]
        if isinstance(mode, str):
            return ms.index(ms[mode])
        return int(mode)

    def transmission(self, mode_in="TE0", mode_out="TE0", S=None) -> float:
        """Power from left mode mode_in into right mode mode_out, |S21|^2."""
        S = S or self.S
        return float(abs(S["S21"][self._index(1, mode_out), self._index(0, mode_in)]) ** 2)

    def reflection(self, mode_in="TE0", mode_out="TE0", S=None) -> float:
        """Power from left mode mode_in reflected into left mode mode_out, |S11|^2."""
        S = S or self.S
        return float(abs(S["S11"][self._index(0, mode_out), self._index(0, mode_in)]) ** 2)

    def mode_powers(self, mode_in="TE0"):
        """For unit power in left mode mode_in: arrays (transmitted, reflected) of the power in
        each right / left mode. Only guided-mode entries mean power that stays in the waveguide."""
        i = self._index(0, mode_in)
        return abs(self.S["S21"][:, i]) ** 2, abs(self.S["S11"][:, i]) ** 2

    def length_sweep(self, section: int, lengths, mode_in="TE0", mode_out="TE0") -> np.ndarray:
        """Transmission |S21|^2 (mode_in -> mode_out) as the length of one section varies.

        Only the propagation phases change, so no modes are solved again: the cells of that
        section are stretched in proportion. (Valid because a taper's cross-section is a
        function of u = z / L, so its cells keep their cross-sections when L changes.)"""
        out = []
        for L in np.atleast_1d(lengths):
            Ls = list(self.lengths)
            Ls[section] = float(L)
            out.append(self.transmission(mode_in, mode_out, S=self._cascade(Ls)))
        return np.array(out)

    def __repr__(self):
        a, b = self.port_modes
        return (f"EMEResult: {len(self._cells)} cells, {len(a)} modes per cell, wavelength {self.wavelength} um; "
                f"TE0 -> TE0 transmission {self.transmission():.6f}")


def _key(shapes):
    """A hashable description of a list of shapes, to spot cells with the same cross-section."""
    out = []
    for s in shapes:
        d = {k: v for k, v in vars(s).items() if k != "name"}
        out.append((type(s).__name__, repr(sorted((k, repr(v)) for k, v in d.items()))))
    return tuple(out)


def _edges(c):
    c = np.asarray(c)
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])
