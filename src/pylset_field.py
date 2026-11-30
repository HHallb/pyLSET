# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import inspect
import numpy as np
import torch
from scipy import ndimage as ndi
from typing import Union, List, Optional, Dict, Any, Callable, Tuple

FACES = ('x-', 'x+', 'y-', 'y+', 'z-', 'z+')
SCHEMES = {'implicit': 'Implicit', 'crank-nicolson': 'Crank-Nicolson', 'cranknicolson': 'Crank-Nicolson',
           'explicit': 'Explicit', 'steady': 'Steady'}
BC_KINDS = {'periodic': 'Periodic', 'dirichlet': 'Dirichlet', 'neumann': 'Neumann', 'robin': 'Robin',
            'radiation': 'Radiation'}

Value = Union[float, np.ndarray, torch.Tensor, Callable]


def _pos(t: torch.Tensor, dim: int) -> int:
    return dim if dim >= 0 else t.dim() + dim


def _shift_down_dim(f: torch.Tensor, dim: int, periodic: bool) -> torch.Tensor:
    """g[i] = f[i - 1] along dim, wrapping if periodic and zero at i = 0 otherwise."""
    if periodic:
        return torch.roll(f, shifts=1, dims=dim)
    g = torch.zeros_like(f)
    n = f.shape[dim]
    g.narrow(dim, 1, n - 1).copy_(f.narrow(dim, 0, n - 1))
    return g


def _pair_mean(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Mean of neighboring pairs of cells along dim."""
    d = _pos(t, dim)
    return t.unflatten(d, (t.shape[d] // 2, 2)).mean(d + 1)


def _pair_select(t: torch.Tensor, dim: int, which: int) -> torch.Tensor:
    """Every second cell along dim, starting at `which`."""
    d = _pos(t, dim)
    return t.unflatten(d, (t.shape[d] // 2, 2)).select(d + 1, which)


def _prolong_axis(c: torch.Tensor, a: int, periodic: bool) -> torch.Tensor:
    """Linear interpolation from coarse to fine cell centers along axis a (weights 3/4 and 1/4)."""
    n = c.shape[a]
    if periodic:
        cm, cp = torch.roll(c, 1, dims=a), torch.roll(c, -1, dims=a)
    else:
        cm = torch.cat([c.narrow(a, 0, 1), c.narrow(a, 0, n - 1)], dim=a)
        cp = torch.cat([c.narrow(a, 1, n - 1), c.narrow(a, n - 1, 1)], dim=a)
    return torch.stack([0.75 * c + 0.25 * cm, 0.75 * c + 0.25 * cp], dim=a + 1).flatten(a, a + 1)


def _restrict_axis(f: torch.Tensor, a: int, periodic: bool) -> torch.Tensor:
    """Transpose of `_prolong_axis()` divided by 2, so that the coarse value is a weighted mean."""
    fe, fo = _pair_select(f, a, 0), _pair_select(f, a, 1)
    n = fe.shape[a]
    if periodic:
        up, dn = torch.roll(fe, -1, dims=a), torch.roll(fo, 1, dims=a)
    else:
        up = torch.cat([fe.narrow(a, 1, n - 1), fo.narrow(a, n - 1, 1)], dim=a)
        dn = torch.cat([fe.narrow(a, 0, 1), fo.narrow(a, 0, n - 1)], dim=a)
    return 0.375 * (fe + fo) + 0.125 * (up + dn)


def _radiation_surface(uc, K, s, g):
    """
    Surface value ub of a radiating surface behind the conductance K (per unit area) from
    the cell value uc, from K (uc - ub) = s (ub^4 - g^4) by Newton iterations, which
    converge monotonically from max(uc, g) since the residual is convex and increasing
    for ub >= 0. Returns ub and the linearization of the outward flux s (ub^4 - g^4) at
    ub, alpha ub - beta with alpha = 4 s ub^3 and beta = s (g^4 + 3 ub^4).
    """
    g4 = g ** 4
    ub = torch.clamp(torch.maximum(uc, torch.as_tensor(g, dtype=uc.dtype, device=uc.device)), min=0.0)
    for _ in range(60):
        d = (s * (ub ** 4 - g4) - K * (uc - ub)) / (4.0 * s * ub ** 3 + K)
        ub = torch.clamp(ub - d, min=0.0)
        if float(torch.max(torch.abs(d))) <= 1.0e-14 * max(float(torch.max(ub)), 1.0e-300):
            break
    return ub, 4.0 * s * ub ** 3, s * (g4 + 3.0 * ub ** 4)


class _MultigridLevel:
    """
    One grid level of the operator A = d0 - scale L, with L = div(k grad) and its
    linear boundary terms, per unit volume.
    """

    COARSE_CELLS = 512          # coarsest grid solved directly when it has at most this many cells

    def __init__(self, shape, h, periodic, d0, g, kcell, faces, scale, dtype, device, pinned=None):
        self.shape = list(shape)
        self.h = list(h)
        self.periodic = list(periodic)
        self.nd = len(shape)
        self.d0_base = d0
        self.pinned = pinned                       # identity rows of removed cells ('Steady'), not coarsened into partial cells
        self.d0 = d0 if pinned is None else d0 + pinned
        self.g = g
        self.kcell = kcell
        self.faces = faces                          # (a, side, kind, alpha) of 'Dirichlet' and 'Robin' faces,
                                                    # 'Radiation' faces as 'Robin' with their linearized coefficient
        self.scale = scale
        self.coarsened = None                       # axes coarsened from this level to the next
        self.gh = []
        for a, side, kind, alpha in faces:
            kb = kcell.narrow(a, 0 if side == 0 else shape[a] - 1, 1) if isinstance(kcell, torch.Tensor) else kcell
            if kind == 'Dirichlet':
                G = 2.0 * kb / h[a]
            else:
                G = alpha / (1.0 + 0.5 * alpha * h[a] / kb)
            self.gh.append((a, side, scale * G / h[a]))
        self.dtype, self.device = dtype, device
        diag = torch.zeros(self.shape, dtype=dtype, device=device).add_(self.d0)
        for a in range(self.nd):
            ga = g[a]
            if isinstance(ga, torch.Tensor):
                diag.add_(ga).add_(_shift_down_dim(ga, a, periodic[a]))
            else:
                diag.add_(2.0 * ga)
        for a, side, Gh in self.gh:
            diag.narrow(a, 0 if side == 0 else shape[a] - 1, 1).add_(Gh)
        self.diag = diag
        self.chol = None

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        out = x * self.d0 if not (isinstance(self.d0, float) and self.d0 == 0.0) else torch.zeros_like(x)
        for a in range(self.nd):
            dim = a - self.nd
            fp = self.g[a] * (torch.roll(x, shifts=-1, dims=dim) - x)
            out.sub_(fp).add_(_shift_down_dim(fp, dim, self.periodic[a]))
        for a, side, Gh in self.gh:
            dim = a - self.nd
            i = 0 if side == 0 else self.shape[a] - 1
            out.narrow(dim, i, 1).add_(Gh * x.narrow(dim, i, 1))
        return out

    def coarsen(self):
        """The next coarser level, or None when no axis can be halved or the grid is small."""
        cz = [n % 2 == 0 and n >= 4 for n in self.shape]
        if not any(cz) or int(np.prod(self.shape)) <= self.COARSE_CELLS:
            return None
        self.coarsened = cz

        def mean_cells(t):
            if not isinstance(t, torch.Tensor):
                return t
            for b in range(self.nd):
                if cz[b] and t.shape[b] > 1:
                    t = _pair_mean(t, b)
            return t

        g = []
        for a in range(self.nd):
            ga = self.g[a]
            if isinstance(ga, torch.Tensor):
                t = _pair_select(ga, a, 1) if cz[a] else ga      # coarse face = fine face on the + side of odd cells
                for b in range(self.nd):
                    if b != a and cz[b]:
                        t = _pair_mean(t, b)
                ga = t
            g.append(ga / 4.0 if cz[a] else ga)
        faces = [(a, side, kind, mean_cells(alpha)) for a, side, kind, alpha in self.faces]
        shape = [n // 2 if c else n for n, c in zip(self.shape, cz)]
        h = [hh * 2.0 if c else hh for hh, c in zip(self.h, cz)]
        pinned = None
        if self.pinned is not None:
            value = float(self.pinned.max())
            full = mean_cells((self.pinned > 0).to(self.dtype)) > 0.999      # coarse cells with all children removed
            pinned = full.to(self.dtype) * value
        return _MultigridLevel(shape, h, self.periodic, mean_cells(self.d0_base), g, mean_cells(self.kcell), faces,
                               self.scale, self.dtype, self.device, pinned)

    def restrict(self, r: torch.Tensor) -> torch.Tensor:
        for a in range(self.nd):
            if self.coarsened[a]:
                r = _restrict_axis(r, a, self.periodic[a])
        return r

    def prolong(self, e: torch.Tensor) -> torch.Tensor:
        for a in range(self.nd):
            if self.coarsened[a]:
                e = _prolong_axis(e, a, self.periodic[a])
        return e

    def coarse_solve(self, b: torch.Tensor) -> torch.Tensor:
        n = int(np.prod(self.shape))
        if n <= self.COARSE_CELLS:
            if self.chol is None:
                eye = torch.eye(n, dtype=b.dtype, device=b.device).reshape([n] + self.shape)
                A = self.apply(eye).reshape(n, n)
                A = 0.5 * (A + A.T)
                L, info = torch.linalg.cholesky_ex(A)
                self.chol = L if int(info) == 0 else torch.linalg.pinv(A)
                self.chol_is_factor = int(info) == 0
            if self.chol_is_factor:
                return torch.cholesky_solve(b.reshape(n, 1), self.chol).reshape(self.shape)
            return (self.chol @ b.reshape(n)).reshape(self.shape)
        winv = 1.0 / self.diag.clamp_min(1.0e-300)
        x = winv * b
        for _ in range(39):
            x.add_(winv * (b - self.apply(x)))
        return x


def _vcycle(levels, i: int, b: torch.Tensor, nu: int, omega: float) -> torch.Tensor:
    """Symmetric V-cycle with `nu` weighted Jacobi sweeps before and after the coarse correction."""
    lv = levels[i]
    if i == len(levels) - 1:
        return lv.coarse_solve(b)
    winv = omega / lv.diag.clamp_min(1.0e-300)
    x = winv * b
    for _ in range(nu - 1):
        x.add_(winv * (b - lv.apply(x)))
    x.add_(lv.prolong(_vcycle(levels, i + 1, lv.restrict(b - lv.apply(x)), nu, omega)))
    for _ in range(nu):
        x.add_(winv * (b - lv.apply(x)))
    return x


class setup_field:
    """
    Scalar field, such as temperature or concentration, on the grid of a level set simulation.

    The field u follows the transient diffusion equation

        c du/dt = div(k grad u) + Q,

    with the capacity c, the conductivity k and the volumetric source Q. It is
    discretized by finite volumes on the cell centered grid of the simulation,
    with the conductivity at a face between two cells taken as the harmonic mean
    of the cell values, which keeps the flux continuous where k jumps. Each face
    of the domain has its own boundary condition (`set_bc()`). Axes that are
    periodic for the level sets are periodic for the field.

    A field is created by `setup_simulation.add_scalar_field()` and advanced to
    the time of the level sets by `setup_simulation.do_field_update()`, or by a
    chosen time step with `do_update()`.
    """

    MAX_NEWTON = 50             # largest number of linear solves per update for 'Radiation' conditions

    def __init__(self, sim: Any, name: str, value: Value = 0.0, capacity: Value = 1.0,
                 conductivity: Value = 1.0, source: Value = 0.0, time_scheme: str = 'Implicit',
                 tolerance: float = 1.0e-8, max_iterations: int = 2000, cfl: float = 0.5,
                 preconditioner: str = 'Multigrid') -> None:
        """
        Initialize a scalar field. Use `setup_simulation.add_scalar_field()` rather than calling this directly.

        Parameters
        ----------
        sim : setup_simulation
            Simulation whose grid, device and precision the field uses.
        name : str
            Name of the field.
        value : float, ndarray or callable, optional
            Initial value, a number, an array of shape `ndiv` or a function
            of the cell center coordinates `f(x, y)` or `f(x, y, z)`.
        capacity : float, ndarray or callable, optional
            Capacity c (for heat conduction the density times the specific heat).
            A function is called with the field `f(u)` at the start of each step.
        conductivity : float, ndarray or callable, optional
            Conductivity k, given like the capacity.
        source : float, ndarray or callable, optional
            Volumetric source Q. A function is called as `f(x, y, t)` or
            `f(x, y, z, t)` with the cell center coordinates on the device.
        time_scheme : str, optional
            'Implicit' (backward Euler, the default), 'Crank-Nicolson',
            'Explicit' (forward Euler with substeps within the stability limit)
            or 'Steady' (the steady state for the current sources and boundary
            values at each update). The case is ignored.
        tolerance : float, optional
            Relative residual at which the conjugate gradient iterations stop.
        max_iterations : int, optional
            Largest number of conjugate gradient iterations per update.
        cfl : float, optional
            Safety factor on the stability limit of the 'Explicit' scheme.
        preconditioner : str, optional
            'Multigrid' (a geometric multigrid V-cycle, the default) or 'Jacobi'
            (the diagonal) for the conjugate gradient iterations. The case is ignored.
        """
        self._sim = sim
        self._name = str(name)
        self._ndim = sim.get_ndim()
        self._ndiv = [int(n) for n in sim.get_ndiv()]
        self._h = [float(h) for h in sim.get_ddiv()]
        self._periodic = list(sim.get_periodic())
        self._time = sim.get_time()
        self._coords_d = None
        self._tolerance = float(tolerance)
        self._max_iterations = int(max_iterations)
        self._cfl = float(cfl)
        self._iterations = 0
        self._residual = 0.0
        self._newton_iterations = 0
        self._radiation_alpha = {}              # linearized coefficients of 'Radiation' faces, for the multigrid levels
        self._solved = False                    # a 'Steady' field is solved at the first update even at dt = 0
        self._sources = {}                      # localized sources by name, see add_source()
        self._domain_conditions = {}            # conditions on immobile domains, see set_domain_condition()
        self._geometry = None                   # cached geometry of the immobile domains
        self._geometry_key = None
        self._bc = {}
        for a in range(self._ndim):
            for side in (0, 1):
                face = FACES[2 * a + side]
                self._bc[face] = ('Periodic', None, None) if self._periodic[a] else ('Neumann', 0.0, None)
        self.set_time_scheme(time_scheme)
        self.set_preconditioner(preconditioner)
        self.set_capacity(capacity)
        self.set_conductivity(conductivity)
        self.set_source(source)
        self.set_value(value)

# =====================================================================================

    def get_name(self) -> str:
        """
        Get the name of the field.

        Returns
        -------
        name : str
            Name given in `add_scalar_field()`.
        """
        return self._name

# =====================================================================================

    def get_time(self) -> float:
        """
        Get the time up to which the field has been advanced.

        Returns
        -------
        time : float
            Time of the field.
        """
        return self._time

# =====================================================================================

    def _restore_time(self, time: float) -> None:
        """Set the time of the field when it is restored from a file, where it counts as solved."""
        self._time = float(time)
        self._solved = True

# =====================================================================================

    def set_time_scheme(self, time_scheme: str) -> None:
        """
        Set the time integration scheme.

        Parameters
        ----------
        time_scheme : str
            'Implicit', 'Crank-Nicolson', 'Explicit' or 'Steady'. The case is ignored.
        """
        ts = SCHEMES.get(str(time_scheme).lower().replace(' ', ''))
        if ts is None:
            raise ValueError("time_scheme must be 'Implicit', 'Crank-Nicolson', 'Explicit' or 'Steady'")
        self._time_scheme = ts

# =====================================================================================

    def set_preconditioner(self, preconditioner: str) -> None:
        """
        Set the preconditioner of the conjugate gradient iterations.

        Parameters
        ----------
        preconditioner : str
            'Multigrid' or 'Jacobi'. The case is ignored.
        """
        pc = {'multigrid': 'Multigrid', 'jacobi': 'Jacobi'}.get(str(preconditioner).lower())
        if pc is None:
            raise ValueError("preconditioner must be 'Multigrid' or 'Jacobi'")
        self._preconditioner = pc

# =====================================================================================

    def get_time_scheme(self) -> str:
        """
        Get the time integration scheme.

        Returns
        -------
        time_scheme : str
            'Implicit', 'Crank-Nicolson', 'Explicit' or 'Steady'.
        """
        return self._time_scheme

# =====================================================================================

    def _get_coordinates(self) -> List[torch.Tensor]:
        """Cell center coordinates on the device, shaped to broadcast over the grid."""
        if self._coords_d is None:
            self._coords_d = []
            for a in range(self._ndim):
                shape = [1] * self._ndim
                shape[a] = self._ndiv[a]
                self._coords_d.append(self._sim.to_device(self._sim.get_coordinates(a)).reshape(shape))
        return self._coords_d

# =====================================================================================

    def _to_grid(self, value: Union[float, np.ndarray, torch.Tensor], name: str) -> Union[float, torch.Tensor]:
        """A number stays a number, an array of shape `ndiv` becomes a device tensor."""
        if isinstance(value, (int, float, np.floating, np.integer)):
            return float(value)
        t = self._sim.to_device(value)
        if t.dim() == 0:
            return float(t)
        if list(t.shape) != self._ndiv:
            raise ValueError(f"{name} must be a number or an array of shape {self._ndiv}, got shape {list(t.shape)}")
        return t

# =====================================================================================

    def set_value(self, value: Value) -> None:
        """
        Set the field values.

        Parameters
        ----------
        value : float, ndarray or callable
            A number, an array of shape `ndiv` or a function of the cell center
            coordinates, `f(x, y)` or `f(x, y, z)`, evaluated on the device.
        """
        if callable(value):
            value = value(*self._get_coordinates())
            if isinstance(value, torch.Tensor) and value.dim() > 0:
                value = value.expand(self._ndiv)              # functions may omit coordinates
        v = self._to_grid(value, 'value')
        if isinstance(v, float):
            self._u_d = torch.full(self._ndiv, v, dtype=self._sim.get_dtype_gpu(), device=self._sim.get_device())
        else:
            self._u_d = torch.broadcast_to(v, self._ndiv).contiguous()

# =====================================================================================

    def get_value(self) -> np.ndarray:
        """
        Get the field values.

        Returns
        -------
        u : ndarray of shape `ndiv`
            Host copy of the field.
        """
        return self._sim.to_host(self._u_d)

# =====================================================================================

    def get_value_device(self) -> torch.Tensor:
        """
        Get the field on the computing device (not a copy, do not change it in place).

        Returns
        -------
        u : torch.Tensor of shape `ndiv`
            Field on the device.
        """
        return self._u_d

# =====================================================================================

    def set_capacity(self, capacity: Value) -> None:
        """
        Set the capacity c.

        Parameters
        ----------
        capacity : float, ndarray or callable
            A positive number, an array of shape `ndiv`, or a function of the
            field, `f(u)`, evaluated at the start of each update.
        """
        self._capacity = capacity if callable(capacity) else self._to_grid(capacity, 'capacity')

# =====================================================================================

    def set_conductivity(self, conductivity: Value) -> None:
        """
        Set the conductivity k.

        Parameters
        ----------
        conductivity : float, ndarray or callable
            A nonnegative number, an array of shape `ndiv`, or a function of the
            field, `f(u)`, evaluated at the start of each update.
        """
        self._conductivity = conductivity if callable(conductivity) else self._to_grid(conductivity, 'conductivity')

# =====================================================================================

    def set_source(self, source: Value) -> None:
        """
        Set the volumetric source Q.

        Parameters
        ----------
        source : float, ndarray or callable
            A number, an array of shape `ndiv`, or a function `f(x, y, t)` or
            `f(x, y, z, t)` of the cell center coordinates on the device and the
            time. A function with one more argument, `f(x, y, t, u)` or
            `f(x, y, z, t, u)`, also receives the field, taken at the start of the
            step, for example for heat generation that depends on temperature.
            Localized and moving sources are added with `add_source()`.
        """
        self._source = source if callable(source) else self._to_grid(source, 'source')
        self._source_reads_field = False
        if callable(source):
            try:
                npar = len(inspect.signature(source).parameters)
            except (TypeError, ValueError):
                npar = self._ndim + 1
            self._source_reads_field = npar >= self._ndim + 2

# =====================================================================================

    def add_source(self, power: Union[float, Callable], radius: float, center: Optional[Any] = None,
                   path: Optional[Union[np.ndarray, Callable]] = None, profile: str = 'Gaussian',
                   time: Optional[Tuple[float, float]] = None, name: Optional[str] = None) -> str:
        """
        Add a localized source, at rest or moving, for example a laser or electron beam.

        The source deposits the total `power` (the integral of Q over the
        domain, energy per time for heat), distributed as a Gaussian
        `Q ~ exp(-2 r^2 / radius^2)`, so that `radius` is the 1/e^2 radius as is
        common for laser beams, or uniformly over a disc (2D) or sphere (3D) of
        the given radius with an edge smoothed over one grid spacing. The
        discrete profile is normalized so that the deposited power is exact on
        any grid, and the part of a source that lies outside a nonperiodic face
        is lost. In each update the source is averaged over the step, with the
        center sampled along the path at intervals of at most half the radius,
        so a fast source leaves a continuous track. Sources are evaluated in a
        box around their path, not on the whole grid.

        Parameters
        ----------
        power : float or callable
            Total power, a number or a function of the time `f(t)`.
        radius : float
            The 1/e^2 radius of a 'Gaussian' source or the radius of a 'Uniform' source.
        center : sequence of float, optional
            Position of a source at rest.
        path : ndarray or callable, optional
            Position of a moving source, an array of rows (t, x, y) or
            (t, x, y, z) interpolated linearly in time and constant before the
            first and after the last row, or a function `f(t)` that returns the
            coordinates.
        profile : str, optional
            'Gaussian' (default) or 'Uniform'. The case is ignored.
        time : tuple of float, optional
            Interval (t_on, t_off) in which the source is active. Always active if None.
        name : str, optional
            Name of the source, used by `remove_source()`. A name is generated if None.

        Returns
        -------
        name : str
            Name of the source.
        """
        if (center is None) == (path is None):
            raise ValueError("give either center or path")
        prof = {'gaussian': 'Gaussian', 'uniform': 'Uniform'}.get(str(profile).lower())
        if prof is None:
            raise ValueError("profile must be 'Gaussian' or 'Uniform'")
        if radius <= 0.0:
            raise ValueError(f"radius must be positive, got {radius}")
        if path is not None and not callable(path):
            path = np.asarray(path, dtype=float)
            if path.ndim != 2 or path.shape[1] != self._ndim + 1:
                raise ValueError(f"path must have rows (t, coordinates) of length {self._ndim + 1}")
            path = path[np.argsort(path[:, 0])]
        if center is not None:
            center = np.asarray(center, dtype=float).reshape(self._ndim)
        if name is None:
            name = f'source_{len(self._sources)}'
            while name in self._sources:
                name += '_'
        self._sources[name] = dict(power=power, radius=float(radius), center=center, path=path, profile=prof,
                                   window=None if time is None else (float(time[0]), float(time[1])))
        return name

# =====================================================================================

    def remove_source(self, name: str) -> None:
        """
        Remove a localized source.

        Parameters
        ----------
        name : str
            Name returned by `add_source()`.
        """
        if name not in self._sources:
            raise KeyError(f"No source named {name!r}, the sources are {list(self._sources)}")
        del self._sources[name]

# =====================================================================================

    def get_sources(self) -> List[str]:
        """
        Get the names of the localized sources.

        Returns
        -------
        names : list of str
            Names of the sources added with `add_source()`.
        """
        return list(self._sources)

# =====================================================================================

    def _source_center(self, src: Dict[str, Any], t: float) -> np.ndarray:
        """Center of a source at time t."""
        if src['center'] is not None:
            return src['center']
        path = src['path']
        if callable(path):
            return np.asarray(path(t), dtype=float).reshape(self._ndim)
        return np.array([np.interp(t, path[:, 0], path[:, 1 + a]) for a in range(self._ndim)])

# =====================================================================================

    def _add_local_sources(self, b: torch.Tensor, t0: float, t1: float) -> None:
        """
        Add the localized sources, averaged over [t0, t1] (at t0 if t1 == t0), to b.
        """
        dev, dt_ = b.device, b.dtype
        vcell = float(np.prod(self._h))
        L = [n * h for n, h in zip(self._ndiv, self._h)]
        for src in self._sources.values():
            lo, hi = t0, t1
            if src['window'] is not None:
                if t1 > t0:
                    lo, hi = max(lo, src['window'][0]), min(hi, src['window'][1])
                    if hi <= lo:
                        continue
                elif not src['window'][0] <= t0 <= src['window'][1]:
                    continue
            w = src['radius']
            if t1 > t0:
                probe = np.array([self._source_center(src, lo + (hi - lo) * f) for f in np.linspace(0.0, 1.0, 9)])
                length = float(np.sum(np.linalg.norm(np.diff(probe, axis=0), axis=1)))
                ns = int(min(256, max(1, np.ceil(length / (0.5 * w)))))
                times = lo + (np.arange(ns) + 0.5) * (hi - lo) / ns
                share = (hi - lo) / ns / (t1 - t0)
            else:
                times, share = np.array([t0]), 1.0
            centers = np.array([self._source_center(src, t) for t in times])
            pw = src['power']
            powers = np.array([float(pw(t)) if callable(pw) else float(pw) for t in times]) * share
            reach = 2.5 * w if src['profile'] == 'Gaussian' else w + 1.5 * max(self._h)
            # Box of cells around the samples, per axis: indices (wrapped or clipped) and coordinates
            idx, xs, full = [], [], []
            for a in range(self._ndim):
                h, n = self._h[a], self._ndiv[a]
                i0 = int(np.floor((centers[:, a].min() - reach) / h - 0.5))
                i1 = int(np.ceil((centers[:, a].max() + reach) / h - 0.5))
                if self._periodic[a] and i1 - i0 + 1 >= n:
                    i0, i1 = 0, n - 1
                    full.append(True)
                else:
                    full.append(False)
                ii = np.arange(i0, i1 + 1)
                idx.append(ii)
                xs.append(torch.as_tensor((ii + 0.5) * h, dtype=dt_, device=dev))
            acc = torch.zeros([len(ii) for ii in idx], dtype=dt_, device=dev)
            for c_s, p_s in zip(centers, powers):
                if p_s == 0.0:
                    continue
                r2 = 0.0
                for a in range(self._ndim):
                    d = xs[a] - c_s[a]
                    if full[a]:
                        d = d - L[a] * torch.round(d / L[a])
                    shape = [1] * self._ndim
                    shape[a] = -1
                    r2 = r2 + (d * d).reshape(shape)
                if src['profile'] == 'Gaussian':
                    val = torch.exp(-2.0 * r2 / w ** 2)
                else:
                    val = ((w - torch.sqrt(r2)) / min(self._h) + 0.5).clamp_(0.0, 1.0)
                tot = float(val.sum()) * vcell
                if tot > 0.0:
                    acc.add_(val, alpha=p_s / tot)
            # Scatter into the grid, wrapping periodic axes and dropping cells outside other faces
            keep, gidx = [], []
            for a in range(self._ndim):
                ii, n = idx[a], self._ndiv[a]
                if self._periodic[a]:
                    k_ = np.ones(ii.size, dtype=bool)
                    gi = np.mod(ii, n)
                else:
                    k_ = (ii >= 0) & (ii < n)
                    gi = ii
                keep.append(np.flatnonzero(k_))
                gidx.append(gi[k_])
            if any(k.size == 0 for k in keep):
                continue
            sub = acc[np.ix_(*keep)]
            grid_idx = [torch.as_tensor(g, dtype=torch.long, device=dev) for g in gidx]
            mesh = torch.meshgrid(*grid_idx, indexing='ij')
            b.index_put_(mesh, sub, accumulate=True)

# =====================================================================================

    def set_bc(self, face: str, kind: str, value: Value = 0.0, coefficient: Optional[Value] = None) -> None:
        """
        Set the boundary condition on one face of the domain.

        Parameters
        ----------
        face : str
            'x-', 'x+', 'y-', 'y+' and, in 3D, 'z-' or 'z+'.
        kind : str
            'Dirichlet' (the field `value` on the face), 'Neumann' (the flux
            `value` into the domain, zero for an insulated face), 'Robin' (the
            flux `coefficient (value - u)` into the domain, with the face value u,
            for example convection to a fluid at the temperature `value` with the
            heat transfer coefficient `coefficient`) or 'Radiation' (the flux
            `coefficient (value^4 - u^4)` into the domain, radiation exchange with
            surroundings at the absolute temperature `value`, where `coefficient`
            is the emissivity times the Stefan-Boltzmann constant in the units of
            the field, which must then be an absolute temperature). Faces of
            periodic axes are 'Periodic' and cannot be changed. The case is ignored.
        value : float, ndarray or callable, optional
            A number, an array of the shape of the face (the grid shape without
            the normal axis) or a function of the time `f(t)` that returns either.
        coefficient : float, ndarray or callable, optional
            Transfer coefficient of the 'Robin' condition or emissivity times the
            Stefan-Boltzmann constant of the 'Radiation' condition, given like `value`.

        Raises
        ------
        ValueError
            If the face or the kind is not recognized, or if the face belongs to a
            periodic axis.
        """
        if face not in FACES[:2 * self._ndim]:
            raise ValueError(f"face must be one of {FACES[:2 * self._ndim]}, got {face!r}")
        k = BC_KINDS.get(str(kind).lower())
        if k is None or k == 'Periodic':
            raise ValueError("kind must be 'Dirichlet', 'Neumann', 'Robin' or 'Radiation'")
        a = FACES.index(face) // 2
        if self._periodic[a]:
            raise ValueError(f"face {face} belongs to a periodic axis, set a 'Mirror' boundary for the level sets")
        if k in ('Robin', 'Radiation') and coefficient is None:
            raise ValueError(f"the {k!r} condition needs a coefficient")
        self._bc[face] = (k, value, coefficient)

# =====================================================================================

    def set_domain_condition(self, domain_id: int, kind: Optional[str], value: Value = 0.0,
                             coefficient: Optional[Value] = None, capacity: Optional[Value] = None,
                             conductivity: Optional[Value] = None, source: Optional[Value] = None) -> None:
        """
        Set the field condition of an immobile domain.

        Parameters
        ----------
        domain_id : int
            ID of an immobile domain (see `setup_simulation.set_domain_mobile()`).
        kind : str or None
            'Material' (the domain is part of the problem with its own
            `capacity`, `conductivity` and `source`), 'Dirichlet' (the domain is
            removed and the field takes `value` on its surface), 'Neumann' (the
            domain is removed and its surface gives the flux `value` into the
            rest of the domain, zero for an insulated surface), 'Robin' (the
            surface gives the flux `coefficient (value - u)`) or 'Radiation' (the
            surface gives the flux `coefficient (value^4 - u^4)`, see `set_bc()`). None removes the
            condition, so that the domain is ordinary material again. The case is ignored.
            After each update, the cells of a removed domain hold the surface
            value ('Dirichlet') or the value of the nearest remaining cell.
        value : float or callable, optional
            Surface value or flux, a number or a function of the time `f(t)`.
        coefficient : float or callable, optional
            Transfer coefficient of 'Robin' or emissivity times the Stefan-Boltzmann
            constant of 'Radiation', given like `value`.
        capacity, conductivity : float or callable, optional
            Properties of a 'Material' domain, numbers or functions of the field
            `f(u)`. Properties that are not given keep the values of the surroundings.
        source : float or callable, optional
            Volumetric source in a 'Material' domain, a number or a function `f(t)`.

        Raises
        ------
        ValueError
            If the domain is unknown or mobile, or the kind is not recognized.
        """
        sim = self._sim
        if sim._domain_ids is None or sim._phi_d is None:
            raise ValueError("set the level sets with set_phi() first")
        i = np.flatnonzero(np.asarray(sim._domain_ids) == domain_id)
        if i.size == 0:
            raise ValueError(f"Unknown domain ID {domain_id}")
        if sim._domain_mobile[i[0]]:
            raise ValueError(f"Domain {domain_id} is mobile, conditions can only be set on immobile domains")
        if kind is None:
            self._domain_conditions.pop(int(domain_id), None)
        else:
            k = {'material': 'Material', 'dirichlet': 'Dirichlet', 'neumann': 'Neumann', 'robin': 'Robin',
                 'radiation': 'Radiation'}.get(str(kind).lower())
            if k is None:
                raise ValueError("kind must be 'Material', 'Dirichlet', 'Neumann', 'Robin' or 'Radiation'")
            if k in ('Robin', 'Radiation') and coefficient is None:
                raise ValueError(f"the {k!r} condition needs a coefficient")
            self._domain_conditions[int(domain_id)] = dict(kind=k, value=value, coefficient=coefficient,
                                                           capacity=capacity, conductivity=conductivity, source=source)
        self._geometry = None

# =====================================================================================

    def get_domain_conditions(self) -> Dict[int, str]:
        """
        Get the kinds of the conditions set on immobile domains.

        Returns
        -------
        conditions : dict
            Domain ID to 'Material', 'Dirichlet', 'Neumann', 'Robin' or 'Radiation'.
        """
        return {d: c['kind'] for d, c in self._domain_conditions.items()}

# =====================================================================================

    def _domain_level_set(self, domain_id: int) -> torch.Tensor:
        """Level set of one domain, separated from other domains that share its field."""
        sim = self._sim
        ids = np.asarray(sim._domain_ids)
        k = int(np.asarray(sim._domain_field)[ids == domain_id][0])
        phi = sim._phi_d[k]
        others = ids[np.asarray(sim._domain_field) == k]
        if others.size == 1:
            return phi
        from scipy import ndimage
        dm = sim.get_domain_map()
        lab = np.where(np.isin(dm, others), dm, 0)
        if not np.any(lab == domain_id):
            print(f"Warning: domain {domain_id} is not in the domain map, its whole field is used")
            return phi
        near = ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
        mine = torch.as_tensor(lab[tuple(near)] == domain_id, device=phi.device)
        return torch.where(mine, phi, -phi.abs())

# =====================================================================================

    def _get_geometry(self) -> Optional[Dict[str, Any]]:
        """
        Geometry of the domains with conditions, cached while the level sets are unchanged:
        smoothed indicators of 'Material' domains, and for the removed domains the mask of
        removed cells and, per axis, the cut faces with the fraction theta of the distance
        from the cell center of the remaining cell to the surface and the normal component.
        """
        if not self._domain_conditions:
            return None
        sim = self._sim
        key = (id(sim._phi_d), tuple(int(f) for f in np.asarray(sim._domain_field)))
        if self._geometry is not None and self._geometry_key == key:
            return self._geometry
        hmin = min(self._h)
        geo = {'material': [], 'removed': None, 'cuts': []}
        removed = None
        for d, cond in self._domain_conditions.items():
            phi = self._domain_level_set(d)
            if cond['kind'] == 'Material':
                geo['material'].append((d, sim.get_heaviside_smoothed(phi, hmin)))
                continue
            inside = phi > 0
            geo.setdefault('inside', {})[d] = inside
            removed = inside.clone() if removed is None else removed | inside
            grad = [g for g in sim.get_gradient(phi)]
            gnorm = torch.sqrt(torch.clamp(sum(g * g for g in grad), min=1.0e-24))
            for a in range(self._ndim):
                phi_p = torch.roll(phi, shifts=-1, dims=a)
                in_p = phi_p > 0
                last = torch.zeros_like(inside)
                if not self._periodic[a]:
                    last.narrow(a, self._ndiv[a] - 1, 1).fill_(True)
                na = (grad[a] / gnorm).abs()
                # remaining cell i, removed neighbor i+1
                m1 = (~inside) & in_p & (~last)
                th1 = torch.where(m1, -phi / (phi_p - phi).clamp_min(1.0e-30), torch.zeros_like(phi)).clamp_(0.01, 1.0)
                # removed cell i, remaining neighbor i+1: the remaining cell is i+1, theta from its side
                m2 = inside & (~in_p) & (~last)
                th2 = torch.where(m2, -phi_p / (phi - phi_p).clamp_min(1.0e-30), torch.zeros_like(phi)).clamp_(0.01, 1.0)
                m2s = torch.roll(m2, shifts=1, dims=a)               # moved to the remaining cell i+1
                th2s = torch.roll(th2, shifts=1, dims=a)
                geo['cuts'].append((d, a, m1, th1, m2s, th2s, na))
        geo['removed'] = removed
        if removed is not None:
            geo['remaining'] = (~removed).to(self._u_d.dtype)
            # Removed cells of domains other than 'Dirichlet' take the value of the nearest remaining cell
            fill = torch.zeros_like(removed)
            for d, inside in geo['inside'].items():
                if self._domain_conditions[d]['kind'] != 'Dirichlet':
                    fill |= inside
            if bool(fill.any()) and not bool(removed.all()):
                _, ind = ndi.distance_transform_edt(removed.cpu().numpy(), sampling=self._h, return_indices=True)
                cells = np.flatnonzero(fill.cpu().numpy())
                source = np.ravel_multi_index(tuple(ind), tuple(self._ndiv)).ravel()[cells]
                geo['fill'] = (torch.as_tensor(cells, device=removed.device),
                               torch.as_tensor(source, device=removed.device))
        self._geometry, self._geometry_key = geo, key
        return geo

# =====================================================================================

    def _get_immersed_terms(self, k: Union[float, torch.Tensor], t: float, geo, u: torch.Tensor):
        """
        Diagonal conductance (per unit volume) and constant part of the conditions on the
        surfaces of removed domains, Gibou et al. (2002) for 'Dirichlet' and the same cut
        distance in series with the transfer coefficient for 'Robin', each face weighted by
        the normal component for 'Robin', 'Radiation' and 'Neumann' so that the total area
        is right. 'Radiation' is linearized at the surface value that follows from u.
        """
        diag = torch.zeros_like(self._u_d)
        const = torch.zeros_like(self._u_d)
        kk = k if isinstance(k, torch.Tensor) else torch.full_like(self._u_d, k)
        for d, a, m1, th1, m2s, th2s, na in geo['cuts']:
            cond = self._domain_conditions[d]
            kind = cond['kind']
            h = self._h[a]
            val = cond['value'](t) if callable(cond['value']) else cond['value']
            for m, th in ((m1, th1), (m2s, th2s)):
                if kind == 'Dirichlet':
                    C = kk / (th * h * h)
                    diag.add_(torch.where(m, C, 0.0))
                    const.add_(torch.where(m, C * float(val), 0.0))
                elif kind == 'Robin':
                    alpha = cond['coefficient'](t) if callable(cond['coefficient']) else cond['coefficient']
                    C = 1.0 / (h * (1.0 / (float(alpha) * na.clamp_min(1.0e-6)) + th * h / kk))
                    diag.add_(torch.where(m, C, 0.0))
                    const.add_(torch.where(m, C * float(val), 0.0))
                elif kind == 'Radiation':
                    sn = (cond['coefficient'](t) if callable(cond['coefficient']) else float(cond['coefficient'])) * na
                    K = kk / (th * h)                                    # cell center to surface, per unit area
                    _, A, B = _radiation_surface(u, K, sn, float(val))
                    den = h * (1.0 + A / K)
                    diag.add_(torch.where(m, A / den, 0.0))
                    const.add_(torch.where(m, B / den, 0.0))
                else:
                    const.add_(torch.where(m, float(val) * na / h, 0.0))
        return diag, const

# =====================================================================================

    def get_bc(self) -> Dict[str, Tuple[str, Any, Any]]:
        """
        Get the boundary conditions of all faces.

        Returns
        -------
        bc : dict
            Face name to the tuple (kind, value, coefficient).
        """
        return dict(self._bc)

# =====================================================================================

    def get_solver_info(self) -> Dict[str, float]:
        """
        Get the iterations and the relative residual of the last implicit update.

        Returns
        -------
        info : dict
            'iterations' (conjugate gradient iterations, summed over the Newton
            iterations), 'residual' (of the last solve) and 'newton_iterations'
            (linear solves for the 'Radiation' conditions, 1 without them).
        """
        return {'iterations': self._iterations, 'residual': self._residual,
                'newton_iterations': self._newton_iterations}

# =====================================================================================

    def _face_slice(self, f: torch.Tensor, a: int, side: int) -> torch.Tensor:
        """View of the cell layer next to face `side` (0 for -, 1 for +) of axis a."""
        return f.narrow(a, 0 if side == 0 else self._ndiv[a] - 1, 1)

# =====================================================================================

    def _face_value(self, value: Value, a: int, t: float) -> Union[float, torch.Tensor]:
        """Boundary value at time t, a number or a tensor shaped like the face layer."""
        if callable(value):
            value = value(t)
        if isinstance(value, (int, float, np.floating, np.integer)):
            return float(value)
        v = self._sim.to_device(value)
        if v.dim() == 0:
            return float(v)
        shape = list(self._ndiv)
        shape[a] = 1
        return v.reshape(shape)

# =====================================================================================

    def _get_properties(self) -> Tuple[Union[float, torch.Tensor], Union[float, torch.Tensor]]:
        """Capacity and conductivity for this update, functions evaluated at the current field."""
        c = self._capacity(self._u_d) if callable(self._capacity) else self._capacity
        k = self._conductivity(self._u_d) if callable(self._conductivity) else self._conductivity
        geo = self._get_geometry()
        if geo is not None:
            for d, H in geo['material']:
                cond = self._domain_conditions[d]
                for name in ('capacity', 'conductivity'):
                    v = cond[name]
                    if v is None:
                        continue
                    v = v(self._u_d) if callable(v) else v
                    if name == 'capacity':
                        c = c * (1.0 - H) + v * H
                    else:
                        k = k * (1.0 - H) + v * H
        if isinstance(c, torch.Tensor) and c.dim() == 0:
            c = float(c)
        if isinstance(k, torch.Tensor) and k.dim() == 0:
            k = float(k)
        return c, k

# =====================================================================================

    def _get_face_conductance(self, k: Union[float, torch.Tensor]) -> List[Union[float, torch.Tensor]]:
        """
        Conductance k_face / h^2 of the face on the + side of every cell along each axis,
        with the harmonic mean of the two cell values, zero on the domain face of a
        nonperiodic axis.
        """
        kf = []
        for a in range(self._ndim):
            h2 = self._h[a] ** 2
            if isinstance(k, float) and self._periodic[a]:
                kf.append(k / h2)
                continue
            kk = k if isinstance(k, torch.Tensor) else torch.full(self._ndiv, k, dtype=self._u_d.dtype,
                                                                  device=self._u_d.device)
            kp = torch.roll(kk, shifts=-1, dims=a)
            g = 2.0 * kk * kp / (kk + kp).clamp_min(1.0e-300) / h2
            if not self._periodic[a]:
                g.narrow(a, self._ndiv[a] - 1, 1).zero_()
            kf.append(g)
        geo = self._get_geometry()
        if geo is not None and geo['removed'] is not None:
            rem = geo['remaining']
            for a in range(self._ndim):
                mask = rem * torch.roll(rem, shifts=-1, dims=a)       # both cells of the face remain
                kf[a] = (kf[a] if isinstance(kf[a], torch.Tensor) else torch.full_like(rem, kf[a])) * mask
        return kf

# =====================================================================================

    def _shift_down(self, f: Union[float, torch.Tensor], a: int) -> Union[float, torch.Tensor]:
        """g[i] = f[i - 1] along axis a, wrapping on periodic axes and zero at i = 0 otherwise."""
        if not isinstance(f, torch.Tensor):
            return f
        if self._periodic[a]:
            return torch.roll(f, shifts=1, dims=a)
        g = torch.zeros_like(f)
        n = self._ndiv[a]
        g.narrow(a, 1, n - 1).copy_(f.narrow(a, 0, n - 1))
        return g

# =====================================================================================

    def _get_boundary_terms(self, k: Union[float, torch.Tensor], t: float, u: Optional[torch.Tensor] = None):
        """
        Linear boundary terms per face: conductance G (flux G (g - u_b) into the
        cell, divided by h) and the constant part, (G g + q)/h. 'Radiation' faces
        and surfaces are linearized at the surface values that follow from u (the
        current field if None), which makes the flux exact for u.
        """
        u = self._u_d if u is None else u
        self._radiation_alpha = {}
        terms = []
        for face, (kind, value, coef) in self._bc.items():
            if kind == 'Periodic' or (kind == 'Neumann' and isinstance(value, (int, float)) and value == 0.0):
                continue
            i = FACES.index(face)
            a, side = i // 2, i % 2
            h = self._h[a]
            kb = self._face_slice(k, a, side) if isinstance(k, torch.Tensor) else k
            if kind == 'Dirichlet':
                G = 2.0 * kb / h
                const = G * self._face_value(value, a, t)
            elif kind == 'Neumann':
                G = 0.0
                const = self._face_value(value, a, t)
            elif kind == 'Robin':                                       # in series with the half cell
                hc = self._face_value(coef, a, t)
                G = hc / (1.0 + 0.5 * h * hc / kb)
                const = G * self._face_value(value, a, t)
            else:                                                       # Radiation, linearized, in series with the half cell
                K = 2.0 * kb / h
                _, alpha, beta = _radiation_surface(self._face_slice(u, a, side), K, self._face_value(coef, a, t),
                                                    self._face_value(value, a, t))
                G = alpha / (1.0 + alpha / K)
                const = beta / (1.0 + alpha / K)
                self._radiation_alpha[face] = alpha
            terms.append((a, side, G / h, const / h))
        geo = self._get_geometry()
        if geo is not None and geo['cuts']:
            diag, const = self._get_immersed_terms(k, t, geo, u)
            terms.append((None, None, diag, const))                     # surfaces of removed domains
        return terms

# =====================================================================================

    def _apply_operator(self, u: torch.Tensor, kf, terms) -> torch.Tensor:
        """L u = div(k grad u) with the linear part of the boundary conditions, per unit volume."""
        out = torch.zeros_like(u)
        for a in range(self._ndim):
            fp = kf[a] * (torch.roll(u, shifts=-1, dims=a) - u)        # flux through the + face of each cell
            out.add_(fp).sub_(self._shift_down(fp, a))
        for a, side, Gh, _ in terms:
            if a is None:
                out.sub_(Gh * u)
            elif not (isinstance(Gh, float) and Gh == 0.0):
                self._face_slice(out, a, side).sub_(Gh * self._face_slice(u, a, side))
        return out

# =====================================================================================

    def _get_constant_part(self, terms, t: float, interval: Optional[Tuple[float, float]] = None) -> torch.Tensor:
        """
        Source and constant boundary terms at time t, per unit volume, with the
        localized sources averaged over `interval` (taken at t if None).
        """
        if callable(self._source):
            args = list(self._get_coordinates()) + [t] + ([self._u_d] if self._source_reads_field else [])
            q = self._source(*args)
        else:
            q = self._source
        b = torch.zeros_like(self._u_d)
        b.add_(q)
        if self._sources:
            self._add_local_sources(b, *(interval if interval is not None else (t, t)))
        geo = self._get_geometry()
        if geo is not None:
            for d, H in geo['material']:
                q_d = self._domain_conditions[d]['source']
                if q_d is not None:
                    b.add_(H * (q_d(t) if callable(q_d) else q_d))
            if geo['removed'] is not None:
                b.mul_(geo['remaining'])                                 # no sources in removed domains
        for a, side, _, const in terms:
            if a is None:
                b.add_(const)
            else:
                self._face_slice(b, a, side).add_(const)
        return b

# =====================================================================================

    def _get_boundary_constant(self, terms) -> torch.Tensor:
        """Constant part of the boundary terms alone, per unit volume."""
        b = torch.zeros_like(self._u_d)
        for a, side, _, const in terms:
            if a is None:
                b.add_(const)
            else:
                self._face_slice(b, a, side).add_(const)
        return b

# =====================================================================================

    def _has_radiation(self) -> bool:
        """True if a face or a removed domain has a 'Radiation' condition."""
        return any(kind == 'Radiation' for kind, _, _ in self._bc.values()) or \
            any(c['kind'] == 'Radiation' for c in self._domain_conditions.values())

# =====================================================================================

    def _solve_system(self, system, x: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Solve the system returned by `system(u)`, the right hand side and the multigrid
        levels linearized at u, from the guess x. With 'Radiation' conditions, Newton
        iterations repeat the linearization at each new solution until the largest change
        is below 10 times the tolerance relative to the largest value. `weight` is passed
        to `_solve()`.
        """
        radiation = self._has_radiation()
        iterations = 0
        for n in range(self.MAX_NEWTON if radiation else 1):
            rhs, levels = system(x)
            x_new = self._solve(levels[0].apply, rhs, self._get_preconditioner(levels), x.clone(), weight)
            iterations += self._iterations
            change = float(torch.max(torch.abs(x_new - x))) if radiation else 0.0
            x = x_new
            if change <= 10.0 * self._tolerance * max(float(torch.max(torch.abs(x))), 1.0e-300):
                break
        else:
            print(f"Warning: field {self._name}: Newton iterations for the radiation conditions stopped after "
                  f"{self.MAX_NEWTON} solves with the change {change:.2e}")
        self._iterations = iterations
        self._newton_iterations = n + 1
        return x

# =====================================================================================

    def _get_diagonal(self, kf, terms) -> torch.Tensor:
        """Diagonal of -L."""
        d = torch.zeros_like(self._u_d)
        for a in range(self._ndim):
            g = kf[a]
            if isinstance(g, torch.Tensor):
                d.add_(g).add_(self._shift_down(g, a))
            else:
                d.add_(2.0 * g)
        for a, side, Gh, _ in terms:
            if a is None:
                d.add_(Gh)
            else:
                self._face_slice(d, a, side).add_(Gh)
        return d

# =====================================================================================

    def _solve(self, apply_A, rhs: torch.Tensor, precondition, x: torch.Tensor,
               weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Preconditioned conjugate gradients for the symmetric positive definite A, from the
        guess x, with the residual relative to the norm of rhs, taken only where `weight`
        is nonzero if given.
        """
        dot = lambda p, q: float(torch.sum(p * q, dtype=torch.float64))
        r = rhs - apply_A(x)
        bw = rhs if weight is None else rhs * weight
        bnorm = np.sqrt(dot(bw, bw))
        if bnorm == 0.0:
            bnorm = 1.0
        rnorm = np.sqrt(dot(r, r))
        it = 0
        if rnorm > self._tolerance * bnorm:
            z = precondition(r)
            p = z.clone()
            rz = dot(r, z)
            while it < self._max_iterations:
                Ap = apply_A(p)
                alpha = rz / dot(p, Ap)
                x.add_(p, alpha=alpha)
                r.sub_(Ap, alpha=alpha)
                it += 1
                rnorm = np.sqrt(dot(r, r))
                if rnorm <= self._tolerance * bnorm:
                    break
                z = precondition(r)
                rz_new = dot(r, z)
                p.mul_(rz_new / rz).add_(z)
                rz = rz_new
            if rnorm > self._tolerance * bnorm:
                print(f"Warning: field {self._name}: conjugate gradients stopped after {it} iterations "
                      f"at the relative residual {rnorm / bnorm:.2e}")
        self._iterations = it
        self._residual = rnorm / bnorm
        return x

# =====================================================================================

    def _get_levels(self, d0, kf, k, scale: float, t: float, terms=None, pinned=None):
        """Fine level of A = d0 - scale L and, for 'Multigrid', its coarser levels."""
        for a, side, Gh, _ in (terms or []):
            if a is None:
                d0 = d0 + scale * Gh                                     # surfaces of removed domains
        faces = []
        for face, (kind, value, coef) in self._bc.items():
            i = FACES.index(face)
            if kind in ('Dirichlet', 'Robin'):
                faces.append((i // 2, i % 2, kind, self._face_value(coef, i // 2, t) if kind == 'Robin' else None))
            elif kind == 'Radiation':
                faces.append((i // 2, i % 2, 'Robin', self._radiation_alpha[face]))
        g = kf if scale == 1.0 else [scale * ga for ga in kf]
        levels = [_MultigridLevel(self._ndiv, self._h, self._periodic, d0, g, k, faces, scale,
                                  self._u_d.dtype, self._u_d.device, pinned)]
        if self._preconditioner == 'Multigrid':
            while True:
                lv = levels[-1].coarsen()
                if lv is None:
                    break
                levels.append(lv)
        return levels

# =====================================================================================

    def _get_preconditioner(self, levels):
        """V-cycle with two weighted Jacobi sweeps before and after, or the diagonal on a single level."""
        if len(levels) == 1:
            minv = 1.0 / levels[0].diag.clamp_min(1.0e-300)
            return lambda r: r * minv
        omega = 2.0 * self._ndim / (2.0 * self._ndim + 1.0)
        return lambda r: _vcycle(levels, 0, r, 2, omega)

# =====================================================================================

    def get_stable_dtime(self) -> float:
        """
        Get the stability limit of the 'Explicit' scheme for the current properties.

        Returns
        -------
        dtime : float
            `cfl` times the forward Euler limit `min(c) / max(diag)`, where diag is
            the diagonal of the discrete operator including the boundary terms.
        """
        c, k = self._get_properties()
        kf = self._get_face_conductance(k)
        d = self._get_diagonal(kf, self._get_boundary_terms(k, self._time))
        cmin = float(torch.min(c)) if isinstance(c, torch.Tensor) else c
        dmax = float(torch.max(d))
        return self._cfl * cmin / dmax if dmax > 0.0 else float('inf')

# =====================================================================================

    def do_update(self, dtime: float) -> None:
        """
        Advance the field by one time step.

        With 'Implicit' and 'Crank-Nicolson', the theta scheme
        `c (u1 - u0)/dt = theta (L u1 + b1) + (1 - theta)(L u0 + b0)`, with
        theta 1 or 1/2, is solved by preconditioned conjugate gradients,
        with the source and boundary values taken at `t + theta dt`. Capacity and
        conductivity functions are evaluated at u0, and the localized sources of
        `add_source()` are averaged over the step. 'Explicit' takes forward
        Euler substeps within `get_stable_dtime()`. 'Steady' solves `L u + b = 0`,
        which is well posed only with a condition that fixes the level of the
        field, so it requires at least one 'Dirichlet', 'Robin' or 'Radiation'
        face or domain. 'Radiation' conditions are linearized at the surface
        values, and the linear solve is repeated in Newton iterations until the
        field no longer changes. 'Explicit' takes the exact radiation flux of
        each substep, with the stability limit of the start of the step.

        Parameters
        ----------
        dtime : float
            Time step, positive, or zero for a 'Steady' solve at the current time.
        """
        if dtime < 0.0 or (dtime == 0.0 and self._time_scheme != 'Steady'):
            return
        c, k = self._get_properties()
        kf = self._get_face_conductance(k)
        t0 = self._time
        if self._time_scheme == 'Explicit':
            nsub = 1
            terms = self._get_boundary_terms(k, t0)
            cmin = float(torch.min(c)) if isinstance(c, torch.Tensor) else c
            dmax = float(torch.max(self._get_diagonal(kf, terms)))
            if dmax > 0.0:
                nsub = max(1, int(np.ceil(dtime * dmax / (self._cfl * cmin))))
            ds = dtime / nsub
            for s in range(nsub):
                t = t0 + s * ds
                terms = self._get_boundary_terms(k, t) if s > 0 else terms
                r = self._apply_operator(self._u_d, kf, terms).add_(self._get_constant_part(terms, t, (t, t + ds)))
                self._u_d.add_(r.div_(c).mul_(ds))
            self._iterations = nsub
            self._residual = 0.0
            self._newton_iterations = 0
        elif self._time_scheme == 'Steady':
            fixed = ('Dirichlet', 'Robin', 'Radiation')
            if not any(kind in fixed for kind, _, _ in self._bc.values()) and \
                    not any(c['kind'] in fixed for c in self._domain_conditions.values()):
                raise ValueError("the 'Steady' scheme needs at least one 'Dirichlet', 'Robin' or 'Radiation' "
                                 "face or domain")
            t1 = t0 + dtime
            base = self._get_constant_part([], t1)
            geo = self._get_geometry()
            pinned = None
            if geo is not None and geo['removed'] is not None:
                # removed cells keep their values through an identity row of the size of the other rows
                kmax = float(torch.max(k)) if isinstance(k, torch.Tensor) else float(k)
                pinned = (1.0 - geo['remaining']) * (2.0 * self._ndim * kmax / min(self._h) ** 2)
                base.add_(pinned * self._u_d)

            def system(u):
                terms = self._get_boundary_terms(k, t1, u)
                return base + self._get_boundary_constant(terms), self._get_levels(0.0, kf, k, 1.0, t1, terms, pinned)
            # the identity rows of removed cells are left out of the norm of the right hand side
            self._u_d = self._solve_system(system, self._u_d.clone(), None if pinned is None else geo['remaining'])
        else:
            # c (u1 - u0)/dt = theta (L1 u1 + b1) + (1 - theta)(L0 u0 + b0) + Q, where L and b differ
            # between the levels only through the linearization of 'Radiation' conditions
            theta = 1.0 if self._time_scheme == 'Implicit' else 0.5
            tt = t0 + theta * dtime
            cdt = c / dtime
            base = self._get_constant_part([], tt, (t0, t0 + dtime)).add_(self._u_d * cdt)
            if theta < 1.0:
                terms0 = self._get_boundary_terms(k, tt, self._u_d)
                base.add_(self._apply_operator(self._u_d, kf, terms0).add_(self._get_boundary_constant(terms0)),
                          alpha=1.0 - theta)

            def system(u):
                terms = self._get_boundary_terms(k, tt, u)
                return (base + theta * self._get_boundary_constant(terms),
                        self._get_levels(cdt, kf, k, theta, tt, terms))
            self._u_d = self._solve_system(system, self._u_d.clone())
        geo = self._get_geometry()
        if geo is not None:
            for d, inside in geo.get('inside', {}).items():
                cond = self._domain_conditions[d]
                if cond['kind'] == 'Dirichlet':                         # removed domains show their surface value
                    v = cond['value'](t0 + dtime) if callable(cond['value']) else cond['value']
                    self._u_d.masked_fill_(inside, float(v))
            if 'fill' in geo:
                cells, source = geo['fill']
                flat = self._u_d.view(-1)
                flat[cells] = flat[source]
        self._time = t0 + dtime
        self._solved = True
