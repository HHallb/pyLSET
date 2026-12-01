# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import numpy as np
import torch
import time
import os
import itertools
from scipy import ndimage as ndi
from scipy import sparse
from typing import Union, List, Optional, Dict, Any, Sequence, Callable, Tuple
from pylset_io import setup_io
from pylset_base import _compile
from pylset_field import setup_field

__version__ = '0.0.1'



def _reads_argument(fn: Callable, position: int) -> bool:
    """
    Whether a function may read its positional argument `position`.

    The bytecode of plain functions, lambdas and bound methods is searched
    for any use of the argument name. Anything else, and functions that use
    `*args`, `**kwargs`, `locals()`, `eval()` or capture the argument in an
    inner function, are assumed to read it.
    """
    import dis
    import types
    if isinstance(fn, types.MethodType):
        fn, position = fn.__func__, position + 1
    code = getattr(fn, '__code__', None)
    if code is None or code.co_flags & 0x0C:              # CO_VARARGS, CO_VARKEYWORDS
        return True
    if position >= code.co_argcount or code.co_varnames[position] in code.co_cellvars:
        return True
    if {'locals', 'vars', 'eval', 'exec'} & set(code.co_names):
        return True
    name = code.co_varnames[position]
    for ins in dis.get_instructions(code):
        val = ins.argval
        if val == name or (isinstance(val, tuple) and name in val):
            return True
    return False


def _reinit_update_dense(buf, coef, tps, tms, hs, nd: int, lead: int):
    """
    One pseudo time step update of the PDE reinitialization in a form suited for
    torch.compile, with the subcell fractions as dense fields (infinite where the
    interface does not cross the link). See setup_simulation._reinit_pde().
    """
    n = [buf.shape[lead + b] - 4 for b in range(nd)]
    pos = coef > 0
    acc = torch.zeros_like(coef)
    for a in range(nd):
        d = lead + a
        sl = [slice(None)] * lead + [slice(2, 2 + v) for v in n]

        def view(start, length):
            s_ = list(sl)
            s_[d] = slice(start, start + length)
            return buf[tuple(s_)]
        c, p, m = view(2, n[a]), view(3, n[a]), view(1, n[a])
        d2 = view(2, n[a] + 2) - 2.0 * view(1, n[a] + 2) + view(0, n[a] + 2)
        d2a, d2b = d2.narrow(d, 0, n[a] + 1), d2.narrow(d, 1, n[a] + 1)
        lim = torch.where(d2a * d2b > 0, torch.where(torch.abs(d2a) < torch.abs(d2b), d2a, d2b), torch.zeros_like(d2a))
        c_p, c_m = lim.narrow(d, 1, n[a]), lim.narrow(d, 0, n[a])
        h = hs[a]
        tp, tm = tps[a], tms[a]
        cp_, cm_ = torch.isfinite(tp), torch.isfinite(tm)
        tpf = torch.where(cp_, tp, torch.ones_like(tp))
        tmf = torch.where(cm_, tm, torch.ones_like(tm))
        dp = torch.where(cp_, -c / (tpf * h) - tpf * c_p / (2.0 * h), (p - c) / h - c_p / (2.0 * h))
        dm = torch.where(cm_, c / (tmf * h) + tmf * c_m / (2.0 * h), (c - m) / h + c_m / (2.0 * h))
        acc = acc + torch.where(pos, torch.maximum(torch.clamp(dm, min=0.0) ** 2, torch.clamp(dp, max=0.0) ** 2),
                                torch.maximum(torch.clamp(dm, max=0.0) ** 2, torch.clamp(dp, min=0.0) ** 2))
    return coef * (torch.sqrt(acc) - 1.0)


def _reinit_step(buf, coef, tps, tms, hs, nd: int, lead: int, in_band):
    """
    One pseudo time step update of the PDE reinitialization and the largest change at points
    inside the band, for the convergence check. The update is applied by the caller, since
    writing into `buf` here would race with the neighbor reads of the same step.
    """
    update = _reinit_update_dense(buf, coef, tps, tms, hs, nd, lead)
    return update, torch.max(torch.abs(update) * in_band)


_COMPILED_REINIT_STEP = None


def _halo_fill(flat, dst, src):
    """Copy `flat[src]` to `flat[dst]`, the ghost cells of a batch of blocks (disjoint from the sources)."""
    flat[dst] = flat[src]


def _apply_update(core, update):
    core.sub_(update)


_COMPILED_HALO_FILL = None
_COMPILED_APPLY_UPDATE = None


class setup_simulation(setup_io):
    """
    Main class for level set simulations of interface networks, for example grain boundaries.

    It combines the inherited capabilities of the class hierarchy:

    - Grid definition and boundary conditions (pylset_grid)
    - Device and precision handling and finite difference operators (pylset_base)
    - Label maps, coloring and signed distance construction (pylset_pre)
    - File I/O (pylset_io)

    Each domain (grain, particle or other region) is represented by a level set
    function `phi` that is a signed distance function, positive inside the domain.
    Without coloring, every domain has its own field. With coloring, domains that
    are not neighbors share a field to reduce memory use. Each domain carries a
    flag stating whether its level set is evolved (mobile) or immobile.

    The class is configured with a parameter dictionary that defaults to the
    values in `DEFAULTS`. A typical time step consists of `do_step_update()`,
    `do_interaction_correction()` and `do_reinitialization()`.
    """

    DEFAULTS = {
        'dtime':                 None,
        'cfl':                   0.5,
        'bc_x':                  'Periodic',
        'bc_y':                  'Periodic',
        'bc_z':                  'Periodic',
        'interface_mobility':    1.0,
        'interface_energy':      1.0,
        'curvature_form':        'Full',
        'update_scheme':         'RK2',
        'sdf_method':            'EDT',
        'reinit_method':         'PDE',
        'reinit_iterations':     None,
        'use_compile':           False,
        'band_width':            6.0,
        'correction_method':     'MBO',
        'use_coloring':          False,
        'coloring_separation':   2,
        'field_batch_size':      'Auto',
        'block_size':            None,
        'contact_condition':     'Neumann',
        'anisotropy_form':       'Heterogeneous',
        'property_smoothing':    2,
        'source_strength':       1.0,
        'junction_weighting':    True,
        'junction_width':        None,
        'stored_energy':         None,
        'velocity_field':        None,
        'advection_scheme':      'WENO5Z',
        'device_type':           'GPU',
        'device_number':         0,
        'dtype_cpu':             np.double,
        'dtype_gpu':             torch.float64,
        'verbose':               False,
        'torch_threads':         os.cpu_count(),
        'torch_threads_interop': os.cpu_count(),
    }

    def __init__(self, domain_size: Union[List[float], np.ndarray], ndiv: Union[List[int], np.ndarray],
                 config: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        """
        Initialize a level set simulation.

        Parameters
        ----------
        domain_size : array_like of float, shape (ndim,)
            Physical size of the domain, [Lx, Ly] in 2D or [Lx, Ly, Lz] in 3D.
        ndiv : array_like of int, shape (ndim,)
            Number of grid points along each axis. Its length sets the dimensionality.
        config : dict, optional
            Configuration parameters as key-value pairs. See the
            [pyLSET overview](core.md) for the complete list.
        **kwargs : dict, optional
            Individual configuration parameters. These override values in `config`.

        Raises
        ------
        ValueError
            If a configuration value is not valid.

        Examples
        --------
        >>> sim = setup_simulation([64.0, 64.0], [128, 128], device_type='CPU')
        >>> sim = setup_simulation([1.0, 1.0, 1.0], [96, 96, 96], config={'bc_z': 'Mirror'})
        """

        # Merge user parameters with defaults, but only use keys present in DEFAULTS
        # ==========================================================================
        cfg = dict(self.DEFAULTS)
        ignored = set()
        if config is not None:
            cfg.update({k: v for k, v in config.items() if k in self.DEFAULTS})
            ignored.update(set(config.keys()) - set(self.DEFAULTS.keys()))
        if kwargs:
            cfg.update({k: v for k, v in kwargs.items() if k in self.DEFAULTS})
            ignored.update(set(kwargs.keys()) - set(self.DEFAULTS.keys()))
        if ignored:
            print(f"Ignored config keys: {ignored}")
        self._config = cfg

        # Initiate the inherited class
        # ============================
        super().__init__(np.asarray(domain_size, dtype=float), np.asarray(ndiv, dtype=int), config=cfg)

        # Handle input arguments
        # ======================
        self.set_dtime(cfg['dtime'])
        self._cfl               = cfg['cfl']
        self.set_curvature_form(cfg['curvature_form'])
        self.set_update_scheme(cfg['update_scheme'])
        self.set_reinit_method(cfg['reinit_method'])
        self._reinit_iterations = cfg['reinit_iterations']
        self._use_compile       = bool(cfg['use_compile'])
        self.set_field_batch_size(cfg['field_batch_size'])
        self._block_size        = cfg['block_size']
        self._block_max_fraction = 0.2   # fraction of active blocks above which the dense iteration is used
        self.set_contact_condition(cfg['contact_condition'])
        self.set_correction_method(cfg['correction_method'])
        self._mobility_fn         = None # Callable giving the mobility of an interface
        self._energy_fn           = None # Callable giving the energy of an interface
        self._mobility_on_device  = False # Call the mobility function with device tensors
        self._energy_on_device    = False # Call the energy function with device tensors
        self._mobility_field      = None # Name of the scalar field passed to the mobility function
        self._energy_field        = None # Name of the scalar field passed to the energy function
        self._field_dependence    = None # (field name, mobility factor, energy factor) on the grid
        self._property_base       = {}   # Mobility, energy and stiffness before the field factors
        self._stiffness_d         = None # Interface stiffness, scalar field in 2D, tensor components in 3D ('Stiffness' form)
        self._stiffness_max_d     = None # Largest eigenvalue of the 3D stiffness tensor
        self._energy_grad_d       = None # Gradient of the energy field ('Gradient' form)
        self._properties_valid    = True
        self._domain_orientations = None
        self._domain_orientations_d = None # Device copy of the orientations and domain IDs, for lookups on the device
        self._source_weights      = None # Per domain weights of the source term correction
        self._source_weight_maps  = None
        self._lambda              = 0.0  # Lagrange multiplier of the 'Lagrange' correction
        self._property_smoothing  = int(cfg['property_smoothing'])
        self._source_strength     = float(cfg['source_strength'])
        self._junction_weighting  = bool(cfg['junction_weighting'])
        self._junction_width      = None if cfg['junction_width'] is None else float(cfg['junction_width'])
        self._junction_weights    = None # Sparse per field source weights near junctions
        self._stored_energy       = None # Stored energy per domain
        self._stored_maps         = None # Grid maps for the stored energy driving force
        self.set_anisotropy_form(cfg['anisotropy_form'])
        self.set_interface_mobility(cfg['interface_mobility'])
        self.set_interface_energy(cfg['interface_energy'])
        self.set_stored_energy(cfg['stored_energy'])
        self._velocity_static     = None # Prescribed velocity components, numbers or tensors
        self._velocity_fn         = None # Callable giving the velocity at a time
        self._velocity_cache      = {}   # Velocity of a callable at recent times
        self._velocity_cache_size = 1
        self._coords_d            = None # Cell center coordinates on the device, broadcastable
        self.set_advection_scheme(cfg['advection_scheme'])
        self.set_velocity_field(cfg['velocity_field'])

        # State variables
        # ===============
        self._phi_d          = None # Level set fields, shape (n_fields, *ndiv)
        self._field_mobile   = None # True for fields that are evolved
        self._time           = 0.0
        self._step           = 0
        self._domain_map_prev = None
        self._contact_cache   = None # Mask and normal of immobile regions, built on demand
        self._scalar_fields   = {}   # Scalar fields by name (pylset_field.setup_field)

# =====================================================================================

    def set_dtime(self, dtime: Optional[float]) -> None:
        """
        Set the time step.

        Parameters
        ----------
        dtime : float or None
            Time step. None selects an automatic time step from the stability
            limit times the safety factor `cfl`.

        Raises
        ------
        ValueError
            If `dtime` is not positive.
        """
        if dtime is not None and dtime <= 0:
            raise ValueError(f"dtime must be positive or None, got {dtime}")
        self._dtime = dtime

# =====================================================================================

    def get_dtime(self) -> float:
        """
        Get the time step used by `do_step_update()`.

        Returns
        -------
        dtime : float
            The set time step, or the automatic time step if none is set.

        Raises
        ------
        ValueError
            If no time step is set and nothing limits the automatic one.
        """
        if self._dtime is not None:
            return self._dtime
        dt = self.get_stable_dtime()
        if not np.isfinite(dt):
            raise ValueError("No stability limit (zero mobility and no velocity), set dtime")
        return dt

# =====================================================================================

    def get_time(self) -> float:
        """
        Get the current simulation time.

        Returns
        -------
        time : float
            Accumulated time.
        """
        return self._time

# =====================================================================================

    def get_step(self) -> int:
        """
        Get the number of completed time steps.

        Returns
        -------
        step : int
            Step counter.
        """
        return self._step

# =====================================================================================

    def set_interface_mobility(self, interface_mobility: Union[float, np.ndarray, Callable],
                               on_device: bool = False, field: Optional[str] = None) -> None:
        """
        Set the interface mobility.

        Parameters
        ----------
        interface_mobility : float, ndarray of shape ndiv or callable
            A constant mobility, a field of local values, or a function
            `f(domain_a, domain_b, normal)` that returns the mobility of the
            interfaces between the domains `domain_a` and `domain_b` (integer
            arrays of length n) with unit normals `normal` (array of shape
            (n, ndim), pointing from `domain_a` into `domain_b`). The function
            must be symmetric, `f(a, b, n) = f(b, a, -n)`. With a function, the
            mobility field is evaluated by `do_property_update()`. A constant
            mobility of zero turns off the curvature motion, for example for
            pure advection by `set_velocity_field()`.
        on_device : bool, optional
            Call the function with torch tensors on the computing device
            (domains as int64, normals in double precision) instead of numpy
            arrays. It must then return a tensor. This avoids copies to the host
            for expensive functions, such as batched grain boundary energy
            models running on a GPU.
        field : str, optional
            Name of a scalar field (`add_scalar_field()`). The function is then
            called as `f(domain_a, domain_b, normal, u)` with the field values u at
            the interface points, and `do_property_update()` must be called after
            the field changes. For a factor on the grid, see `set_field_dependence()`.
        """
        self._property_base.pop('mobility', None)
        if callable(interface_mobility):
            self._mobility_fn = interface_mobility
            self._mobility_on_device = bool(on_device)
            self._mobility_field = field
            self._interface_mobility = 1.0
            self._properties_valid = False
        else:
            if field is not None:
                raise ValueError("field needs a mobility function")
            self._mobility_fn = None
            self._mobility_field = None
            self._interface_mobility = self._set_property(interface_mobility, 'interface_mobility')
        self._apply_field_factors()

# =====================================================================================

    def get_interface_mobility(self) -> Union[float, np.ndarray]:
        """
        Get the interface mobility.

        Returns
        -------
        interface_mobility : float or ndarray
            Constant mobility or host copy of the mobility field.
        """
        m = self._interface_mobility
        return self.to_host(m) if isinstance(m, torch.Tensor) else m

# =====================================================================================

    def set_interface_energy(self, interface_energy: Union[float, np.ndarray, Callable],
                             on_device: bool = False, field: Optional[str] = None) -> None:
        """
        Set the interface energy.

        Parameters
        ----------
        interface_energy : float, ndarray of shape ndiv or callable
            A constant energy, a field of local values, or a function
            `f(domain_a, domain_b, normal)` as described in
            `set_interface_mobility()`. A dependence on `normal` gives an
            inclination dependent energy. For grain boundary energy models that
            take the orientations of the two grains in the boundary frame, such
            as GB5DOF, see `get_boundary_frames()`.
        on_device : bool, optional
            Call the function with torch tensors on the computing device, see
            `set_interface_mobility()`.
        field : str, optional
            Name of a scalar field whose values at the interface points are passed
            as a fourth argument, see `set_interface_mobility()`.
        """
        self._energy_grad_d = None
        self._stiffness_d = None
        self._stiffness_max_d = None
        for key in ('energy', 'stiffness', 'stiffness_max'):
            self._property_base.pop(key, None)
        if callable(interface_energy):
            self._energy_fn = interface_energy
            self._energy_on_device = bool(on_device)
            self._energy_field = field
            self._interface_energy = 1.0
            self._properties_valid = False
        else:
            if field is not None:
                raise ValueError("field needs an energy function")
            self._energy_fn = None
            self._energy_field = None
            self._interface_energy = self._set_property(interface_energy, 'interface_energy')
        self._apply_field_factors()

# =====================================================================================

    def get_interface_energy(self) -> Union[float, np.ndarray]:
        """
        Get the interface energy.

        Returns
        -------
        interface_energy : float or ndarray
            Constant energy or host copy of the energy field.
        """
        g = self._interface_energy
        return self.to_host(g) if isinstance(g, torch.Tensor) else g

# =====================================================================================

    def set_stored_energy(self, stored_energy: Optional[Dict[int, float]]) -> None:
        """
        Set the stored energy of every domain, which adds a driving force at interfaces.

        A domain grows into a neighbor with a higher stored energy. The normal
        velocity of the interface of domain a against domain b, positive when a
        grows, becomes `mu (-gamma kappa + E_b - E_a)`, where kappa is the
        curvature, positive for a convex domain, so that a convex domain
        shrinks. Stored energy
        is energy per volume, in units of interface energy per length. The
        driving force is evaluated by `do_property_update()`, which identifies
        the domains on either side of each interface. The time step is limited
        by `|mu (E_b - E_a)| dt <= cfl h` in addition to the curvature limit.

        Parameters
        ----------
        stored_energy : dict or None
            Maps domain ID to stored energy. Domains that are missing get zero.
            None removes the driving force. Call again to change values during a
            run, for example to model recovery. Immobile domains do not move,
            whatever their stored energy.
        """
        if stored_energy is None:
            self._stored_energy = None
        else:
            self._stored_energy = {int(d): float(e) for d, e in dict(stored_energy).items()}
        self._invalidate_stored_maps()

# =====================================================================================

    def set_velocity_field(self, velocity: Union[None, Sequence, Callable]) -> None:
        """
        Prescribe a velocity field that advects the mobile level set fields.

        The fields then follow `phi_t + u . grad phi = R`, where `R` holds the
        curvature, stored energy and correction terms. The advection term is
        discretized with the scheme set by `set_advection_scheme()`. All mobile
        fields are advected by the same velocity, immobile fields are not. With
        'Mirror' boundaries the ghost cells are even reflections, which is
        consistent only where the normal velocity vanishes at the boundary, so
        interfaces should then stay away from boundaries with inflow or outflow.

        Parameters
        ----------
        velocity : None, sequence or callable
            None removes the velocity field. A sequence holds one component per
            axis, each a number or an array (or tensor) broadcastable to `ndiv`.
            A callable is called as `velocity(x, y, t)` in 2D or
            `velocity(x, y, z, t)` in 3D with the cell center coordinates as
            torch tensors on the device, shaped to broadcast against each other,
            and the time `t`. It returns one component per axis in the same
            forms as a sequence. Using torch functions keeps the evaluation on
            the device. It is evaluated at the stage times of the update scheme.

        Raises
        ------
        ValueError
            If the number of components or their shapes do not fit the grid.

        Examples
        --------
        >>> sim.set_velocity_field([1.0, 0.0])                                   # uniform translation
        >>> sim.set_velocity_field(lambda x, y, t: [-(y - 50.0), x - 50.0])      # rigid rotation
        """
        self._velocity_static = None
        self._velocity_fn = None
        self._velocity_cache = {}
        if velocity is None:
            return
        if callable(velocity):
            self._velocity_fn = velocity
            return
        self._velocity_static = self._get_velocity_components(velocity)

    def get_velocity(self, time: Optional[float] = None) -> Optional[List[Union[float, torch.Tensor]]]:
        """
        Get the prescribed velocity at a time.

        Parameters
        ----------
        time : float, optional
            Time at which a time dependent velocity is evaluated. Defaults to the
            current simulation time.

        Returns
        -------
        velocity : list or None
            One component per axis, each a number or a tensor broadcastable to
            `ndiv`, or None if no velocity field is set.
        """
        if self._velocity_static is not None:
            return self._velocity_static
        if self._velocity_fn is None:
            return None
        t = float(self._time if time is None else time)
        if t not in self._velocity_cache:
            while len(self._velocity_cache) >= self._velocity_cache_size:
                self._velocity_cache.pop(next(iter(self._velocity_cache)))
            if self._coords_d is None:
                self._coords_d = [self.to_device(self.get_coordinates(a)).reshape(
                    [-1 if b == a else 1 for b in range(self._ndim)]) for a in range(self._ndim)]
            self._velocity_cache[t] = self._get_velocity_components(self._velocity_fn(*self._coords_d, t))
        return self._velocity_cache[t]

    def _get_velocity_components(self, velocity: Sequence) -> List[Union[float, torch.Tensor]]:
        """
        Check velocity components and move arrays to the device.
        """
        comps = list(velocity)
        if len(comps) != self._ndim:
            raise ValueError(f"The velocity needs {self._ndim} components, got {len(comps)}")
        out = []
        for a, u in enumerate(comps):
            if isinstance(u, (int, float, np.integer, np.floating)) or (np.ndim(u) == 0 and not isinstance(u, torch.Tensor)):
                out.append(float(u))
                continue
            if isinstance(u, torch.Tensor) and u.dim() == 0:
                out.append(float(u))
                continue
            t = u.to(device=self._device, dtype=self._dtype_gpu) if isinstance(u, torch.Tensor) else self.to_device(np.asarray(u))
            try:
                shape = torch.broadcast_shapes(tuple(t.shape), tuple(int(n) for n in self._ndiv))
            except RuntimeError:
                shape = None
            if shape != tuple(int(n) for n in self._ndiv):
                raise ValueError(f"Velocity component {a} with shape {tuple(t.shape)} does not broadcast to {tuple(self._ndiv)}")
            out.append(t.reshape((1,) * (self._ndim - t.dim()) + tuple(t.shape)))
        return out

    def set_advection_scheme(self, advection_scheme: str) -> None:
        """
        Set the discretization of the advection term of a prescribed velocity field.

        Parameters
        ----------
        advection_scheme : str
            'Upwind' (first order), 'ENO2' (second order ENO, Osher and Shu 1991),
            'WENO5' (fifth order WENO, Jiang and Peng 2000) or 'WENO5Z' (fifth
            order WENO with the weights of Borges et al. 2008, which are less
            dissipative near kinks of the level sets, the default). Case is ignored.

        Raises
        ------
        ValueError
            If the scheme is not recognized.
        """
        sch = {'upwind': 'Upwind', 'eno2': 'ENO2', 'weno5': 'WENO5', 'weno5z': 'WENO5Z'}.get(str(advection_scheme).lower())
        if sch is None:
            raise ValueError("advection_scheme must be 'Upwind', 'ENO2', 'WENO5' or 'WENO5Z'")
        self._advection_scheme = sch

    def get_advection_scheme(self) -> str:
        """
        Get the discretization of the advection term.

        Returns
        -------
        advection_scheme : str
            'Upwind', 'ENO2', 'WENO5' or 'WENO5Z'.
        """
        return self._advection_scheme

# =====================================================================================

    def get_stored_energy(self) -> Optional[Dict[int, float]]:
        """
        Get the stored energy of every domain.

        Returns
        -------
        stored_energy : dict or None
            Maps domain ID to stored energy, or None if no stored energy is set.
        """
        return None if self._stored_energy is None else dict(self._stored_energy)

# =====================================================================================

    def _invalidate_stored_maps(self) -> None:
        """
        Mark the stored energy maps for rebuilding at the next property update.
        """
        self._stored_maps = None
        if getattr(self, '_stored_energy', None) is not None:
            self._properties_valid = False

# =====================================================================================

    def _get_stored_energy_maps(self, nb: Dict[str, np.ndarray], nearest: torch.Tensor,
                                dm: np.ndarray) -> Dict[str, Any]:
        """
        Grid maps for the stored energy driving force.

        At interface points the energy difference `D = E_b - E_a` between the
        domain across the interface (b) and the domain at the point (a) is
        evaluated, together with the field of b. Both are extended to the grid
        by nearest interface point, with `nearest` from
        `_get_nearest_map()`. `dm` is the domain map. The field that owns a point then moves with
        `mu D`, the field across the interface with `-mu D`, and any other
        field with `mu (E_map - E_k)`, where E_map is the stored energy of the
        domain at the point and E_k that of the field (if it holds one domain).
        """
        ids = self._domain_ids
        n_lut = int(ids.max()) + 2                       # last entry serves index -1
        lut = np.zeros(n_lut)
        for d, e in self._stored_energy.items():
            if 0 <= d < n_lut - 1:
                lut[d] = e
        field_of = np.full(n_lut, -1, dtype=np.int64)
        field_of[ids] = self._domain_field
        idx, a, b = nb['index'], nb['domain_a'], nb['domain_b']
        mobile_b = self._field_mobile[np.clip(field_of[b], 0, None)] & (field_of[b] >= 0)
        d_pts = np.where(mobile_b, lut[b] - lut[a], 0.0)
        dev = self._device
        dmi = torch.as_tensor(dm, device=dev).long().remainder_(n_lut)   # -1 becomes the last entry
        own = dmi < n_lut - 1
        lut_d = self.to_device(lut)
        e_map = torch.where(own, lut_d[dmi], self.to_device(lut[a])[nearest])
        f_own = torch.as_tensor(field_of.astype(np.int32), device=dev)[dmi]
        del dmi
        mobile_d = torch.as_tensor(self._field_mobile, device=dev)
        immobile = (f_own >= 0) & ~mobile_d[f_own.clamp(min=0).long()]
        e_field = np.full(self._field_mobile.size, np.nan)
        for k in range(e_field.size):
            members = ids[self._domain_field == k]
            if members.size == 1:
                e_field[k] = lut[members[0]]
        mg = self._interface_mobility
        mob_max = float(torch.max(mg)) if isinstance(mg, torch.Tensor) else float(mg)
        vmax = mob_max * float(np.max(np.abs(d_pts))) if idx.size else 0.0
        return {'D': self.to_device(d_pts)[nearest], 'e_map': e_map, 'f_own': f_own,
                'f_nb': torch.as_tensor(field_of[b].astype(np.int32), device=dev)[nearest],
                'immobile': immobile, 'e_field': e_field, 'vmax': vmax}

# =====================================================================================

    def _get_stored_energy_velocity(self, k: int) -> torch.Tensor:
        """
        Normal velocity of field k from stored energy differences, positive where it grows.
        """
        m = self._stored_maps
        if np.isfinite(m['e_field'][k]):
            other = m['e_map'] - float(m['e_field'][k])
        else:
            other = torch.zeros_like(m['D'])
        v = torch.where(m['f_own'] == int(k), m['D'], torch.where(m['f_nb'] == int(k), -m['D'], other))
        v = v.masked_fill(m['immobile'], 0.0)
        return v * self._interface_mobility

# =====================================================================================

    def set_anisotropy_form(self, anisotropy_form: str) -> None:
        """
        Set how local interface energies enter the evolution equation.

        Parameters
        ----------
        anisotropy_form : str
            'Heterogeneous' multiplies the curvature term by the local product of
            mobility and energy. 'Gradient' adds the term `-mu grad(gamma).grad(phi)`
            (the 'HetGrad' form of Fausty et al. 2018), which acts where the
            energy varies, that is near junctions. Neither reproduces the
            junction angles of unequal energies on its own, use the 'Source'
            correction with junction weights for that (see
            `get_junction_weights()`). 'Stiffness' replaces the energy by the
            interface stiffness, which accounts for the torque from inclination
            dependent energies (Herring 1951). In 2D the stiffness is the scalar
            `gamma + d2gamma/dtheta2`, where theta is the inclination angle. In 3D
            it is the tensor `gamma P + Hess gamma` on the tangent plane, where
            the Hessian is taken on the unit sphere of normals, and the normal
            velocity is `mu Gamma : K` with the curvature tensor
            `K = -P grad(n) P`, whose trace is minus the curvature kappa, so that
            `Gamma = gamma P` gives `-mu gamma kappa`. For a smooth energy this is
            minus the surface divergence of the Cahn-Hoffman vector. The 3D
            tensor needs seven extra grid fields and is only formed when the
            energy function reads its normal argument. The case is ignored.
        """
        af = {'heterogeneous': 'Heterogeneous', 'gradient': 'Gradient', 'stiffness': 'Stiffness'}.get(str(anisotropy_form).lower())
        if af is None:
            raise ValueError("anisotropy_form must be 'Heterogeneous', 'Gradient' or 'Stiffness'")
        self._anisotropy_form = af
        self._stiffness_d = None
        self._stiffness_max_d = None
        if hasattr(self, '_property_base'):
            self._property_base.pop('stiffness', None)
            self._property_base.pop('stiffness_max', None)
        self._properties_valid = False if (getattr(self, '_energy_fn', None) is not None) else getattr(self, '_properties_valid', True)

# =====================================================================================

    def set_domain_orientations(self, orientations: Union[np.ndarray, Dict[int, Any]],
                                convention: str = 'lab_to_crystal') -> None:
        """
        Set the crystal orientation of every domain.

        In 3D, pyLSET stores orientation matrices `g` in the convention of
        texture analysis (Bunge), which transform lab (sample) coordinates into
        crystal coordinates, `v_crystal = g v_lab`. The rows of `g` are the lab
        axes expressed in crystal coordinates. Matrices of rotations that take
        the crystal axes into the lab frame, for example `as_matrix()` of a
        scipy `Rotation` built from crystal to lab, are the transposes and are
        accepted with `convention='crystal_to_lab'`.

        Parameters
        ----------
        orientations : ndarray or dict
            An array in the order of `get_domain_ids()`, with angles (radians) in
            2D or rotation matrices of shape (3, 3) in 3D, or a dict mapping
            domain ID to orientation.
        convention : str, optional
            'lab_to_crystal' (default) or 'crystal_to_lab', for 3D matrices.
        """
        if isinstance(orientations, dict):
            orientations = np.array([orientations[int(d)] for d in self._domain_ids], dtype=float)
        orientations = np.asarray(orientations, dtype=float)
        if orientations.shape[0] != self._domain_ids.size:
            raise ValueError(f"Expected {self._domain_ids.size} orientations, got {orientations.shape[0]}")
        conv = str(convention).lower()
        if conv not in ('lab_to_crystal', 'crystal_to_lab'):
            raise ValueError("convention must be 'lab_to_crystal' or 'crystal_to_lab'")
        if orientations.ndim == 3:
            if conv == 'crystal_to_lab':
                orientations = np.swapaxes(orientations, 1, 2).copy()
            err = np.abs(np.matmul(orientations, np.swapaxes(orientations, 1, 2)) - np.eye(3)).max()
            if err > 1.0e-6 or np.any(np.linalg.det(orientations) < 0):
                raise ValueError("Orientations must be proper rotation matrices")
        self._domain_orientations = orientations
        self._domain_orientations_d = None
        self._properties_valid = False

# =====================================================================================

    def get_domain_orientations(self, domain_ids: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Get domain orientations.

        Parameters
        ----------
        domain_ids : ndarray of int or torch.Tensor, optional
            Domains to look up. Defaults to all domains. With a tensor, the
            orientations are returned as a tensor on its device, which is what
            interface functions evaluated on the device need.

        Returns
        -------
        orientations : ndarray or torch.Tensor
            Orientations in the order of `domain_ids`, angles in 2D and matrices
            `g` (lab to crystal, see `set_domain_orientations()`) in 3D.
        """
        if self._domain_orientations is None:
            raise RuntimeError("No orientations set, call set_domain_orientations() first")
        if domain_ids is None:
            return self._domain_orientations
        if isinstance(domain_ids, torch.Tensor):
            dev = domain_ids.device
            cache = getattr(self, '_domain_orientations_d', None)
            if cache is None or cache[0].device != dev:
                cache = (torch.as_tensor(self._domain_ids, device=dev),
                         torch.as_tensor(self._domain_orientations, dtype=torch.float64, device=dev))
                self._domain_orientations_d = cache
            return cache[1][torch.searchsorted(cache[0], domain_ids.to(cache[0].dtype))]
        idx = np.searchsorted(self._domain_ids, np.asarray(domain_ids))
        return self._domain_orientations[idx]

# =====================================================================================

    def get_boundary_frames(self, domain_a, domain_b, normal):
        """
        Orientations of the two domains at interface points in the boundary frame.

        Returns the matrices used by grain boundary energy models such as
        GB5DOF (Bulatov, Reed and Kumar 2014) for FCC and uGBE for BCC, which
        take the orientations `P` and `Q` of the two grains as crystal to lab
        matrices in a frame where the boundary normal is the x axis, so that
        the first row of `P` is the boundary normal in the crystal frame of the
        first grain. The frame is found by rotating the lab frame so that
        `normal` maps to x. The rotation about the normal is arbitrary, which
        does not change the boundary. A model for the energy of the interfaces
        can then be given to `set_interface_energy()` as

            def energy(domain_a, domain_b, normal):
                P, Q = sim.get_boundary_frames(domain_a, domain_b, normal)
                return gb5dof_batched(P, Q, 'Ni')

        Works with numpy arrays, and with torch tensors on the device for
        functions set with `on_device=True`. 3D only.

        Parameters
        ----------
        domain_a, domain_b : ndarray of int or torch.Tensor, shape (n,)
            Domains on either side of the interface.
        normal : ndarray or torch.Tensor, shape (n, 3)
            Unit normals pointing from `domain_a` into `domain_b`.

        Returns
        -------
        P, Q : ndarray or torch.Tensor, shape (n, 3, 3)
            Crystal to boundary frame matrices of `domain_a` and `domain_b`.
        """
        if self._ndim != 3:
            raise ValueError("get_boundary_frames() is for 3D grids")
        return self.get_boundary_frame_matrices(self.get_domain_orientations(domain_a),
                                                self.get_domain_orientations(domain_b), normal)

# =====================================================================================

    def set_field_dependence(self, field: Optional[str], mobility: Optional[Callable] = None,
                             energy: Optional[Callable] = None) -> None:
        """
        Make the interface mobility and energy depend on a scalar field through factors on the grid.

        The mobility and energy set by `set_interface_mobility()` and
        `set_interface_energy()` (numbers, arrays or functions of the domains and
        the normal) are multiplied at every grid point by `mobility(u)` and
        `energy(u)`, where u is the field. For example, an Arrhenius mobility is
        `mobility=lambda T: torch.exp(-Q / (R * T))` times the prefactor given to
        `set_interface_mobility()`. The factors are applied again after
        `do_field_update()`, `do_property_update()` and changes of the properties,
        so the time step follows the largest product of mobility and energy. A
        factor on the energy also scales the stiffness of the 'Stiffness' form.
        The factor does not depend on the normal or on the domains, so it leaves
        the junction weights unchanged. For a dependence that differs between
        interfaces, give the property function a fourth argument with the `field`
        argument of `set_interface_mobility()` or `set_interface_energy()`.

        Parameters
        ----------
        field : str or None
            Name of the scalar field (`add_scalar_field()`), or None to remove the factors.
        mobility : callable, optional
            Factor `f(u)` on the mobility, called with the field tensor on the
            device. It must return a nonnegative tensor or number.
        energy : callable, optional
            Factor `f(u)` on the energy, called like `mobility`. It must be positive.
        """
        self._restore_property_base()
        if field is None or (mobility is None and energy is None):
            self._field_dependence = None
            return
        self.get_scalar_field(field)                                    # raises if missing
        self._field_dependence = (field, mobility, energy)
        self._apply_field_factors()

# =====================================================================================

    def _restore_property_base(self) -> None:
        """Put back the properties without the field factors."""
        for key, attr in (('mobility', '_interface_mobility'), ('energy', '_interface_energy'),
                          ('stiffness', '_stiffness_d'), ('stiffness_max', '_stiffness_max_d')):
            if key in self._property_base:
                setattr(self, attr, self._property_base.pop(key))
        self._energy_grad_d = None

# =====================================================================================

    def _apply_field_factors(self) -> None:
        """
        Multiply the mobility, energy and stiffness by the field factors, keeping the
        values without factors so that the factors can be applied again when the field changes.
        """
        dep = getattr(self, '_field_dependence', None)
        if dep is None:
            return
        name, f_mob, f_en = dep
        u = self.get_scalar_field(name).get_value_device()

        def factor(fn):
            v = fn(u)
            if isinstance(v, torch.Tensor):
                v = v.to(dtype=self._dtype_gpu)
                if v.dim() > 0:
                    v = torch.broadcast_to(v, tuple(self._ndiv))
            return v

        if f_mob is not None:
            base = self._property_base.setdefault('mobility', self._interface_mobility)
            self._interface_mobility = base * factor(f_mob)
        if f_en is not None:
            fe = factor(f_en)
            base = self._property_base.setdefault('energy', self._interface_energy)
            self._interface_energy = base * fe
            self._energy_grad_d = None
            if self._stiffness_d is not None:
                base = self._property_base.setdefault('stiffness', self._stiffness_d)
                self._stiffness_d = base * fe
            if self._stiffness_max_d is not None:
                base = self._property_base.setdefault('stiffness_max', self._stiffness_max_d)
                self._stiffness_max_d = base * fe

# =====================================================================================

    def _set_property(self, value: Union[float, np.ndarray], name: str) -> Union[float, torch.Tensor]:
        """
        Validate a scalar or field property and move fields to the device.
        """
        if np.isscalar(value):
            if value < 0 or (value == 0 and name != 'interface_mobility'):
                raise ValueError(f"{name} must be positive, got {value}")
            return float(value)
        value = np.asarray(value)
        if tuple(value.shape) != tuple(self._ndiv):
            raise ValueError(f"{name} must be a scalar or have shape {tuple(self._ndiv)}, got {value.shape}")
        if np.any(value < 0):
            raise ValueError(f"{name} must be non-negative")
        return self.to_device(value)

# =====================================================================================

    def _get_reduced_mobility(self) -> Union[float, torch.Tensor]:
        """
        Coefficient of the curvature term, mobility times energy (or stiffness).
        """
        if self._anisotropy_form == 'Stiffness' and self._stiffness_d is not None:
            if self._ndim == 3:
                return self._interface_mobility * self._stiffness_max_d   # largest eigenvalue, for stability
            return self._interface_mobility * self._stiffness_d
        return self._interface_mobility * self._interface_energy

# =====================================================================================

    def set_curvature_form(self, curvature_form: str) -> None:
        """
        Set the discretization of the curvature term.

        Parameters
        ----------
        curvature_form : str
            'Laplacian' uses `mu gamma lap(phi)`, valid while `phi` is a signed
            distance function (Bernacki et al. 2011). 'Full' uses
            `mu gamma |grad phi| div(grad phi/|grad phi|)`. The case is ignored.
        """
        cf = {'laplacian': 'Laplacian', 'full': 'Full'}.get(str(curvature_form).lower())
        if cf is None:
            raise ValueError("curvature_form must be 'Laplacian' or 'Full'")
        self._curvature_form = cf

# =====================================================================================

    def set_update_scheme(self, update_scheme: str) -> None:
        """
        Set the explicit time integration scheme.

        Parameters
        ----------
        update_scheme : str
            'Euler' (forward Euler), 'RK2' or 'RK3' (strong stability preserving
            Runge–Kutta schemes of Shu and Osher 1988). The case is ignored.
        """
        us = {'euler': 'Euler', 'rk2': 'RK2', 'rk3': 'RK3'}.get(str(update_scheme).lower())
        if us is None:
            raise ValueError("update_scheme must be 'Euler', 'RK2' or 'RK3'")
        self._update_scheme = us

# =====================================================================================

    def get_update_scheme(self) -> str:
        """
        Get the time integration scheme.

        Returns
        -------
        update_scheme : str
            'Euler', 'RK2' or 'RK3'.
        """
        return self._update_scheme

# =====================================================================================

    def set_reinit_method(self, method: str) -> None:
        """
        Set the default reinitialization method.

        Parameters
        ----------
        method : str
            'PDE' (second order reinitialization equation with subcell resolution,
            du Chéné, Min and Gibou 2008), 'FSM', 'FMM' (requires scikit-fmm) or
            'Brute' (2D).
        """
        m = str(method).upper()
        if m not in ('PDE', 'FSM', 'FMM', 'BRUTE'):
            raise ValueError("reinit_method must be 'PDE', 'FSM', 'FMM' or 'Brute'")
        self._reinit_method = m

# =====================================================================================

    def set_correction_method(self, method: str) -> None:
        """
        Set the default interaction correction method.

        Parameters
        ----------
        method : str
            'MBO' (Merriman, Bence and Osher 1994), 'Losasso' (Losasso et al.
            2006), 'Lagrange' (Zhao et al. 1996) or 'Source' (Li and Bernacki
            2025). See `do_interaction_correction()`.
        """
        m = str(method).upper()
        if m not in ('MBO', 'LOSASSO', 'LAGRANGE', 'SOURCE'):
            raise ValueError("correction_method must be 'MBO', 'Losasso', 'Lagrange' or 'Source'")
        self._correction_method = m

# =====================================================================================

    def set_field_batch_size(self, field_batch_size: Union[int, str, None]) -> None:
        """
        Set the number of level set fields processed together.

        `do_step_update()` evaluates the right hand side for this many fields at
        a time, which limits the temporary memory to a multiple of the batch
        size rather than of the total number of fields. The time step needs
        about 11 grid arrays of temporary memory per field in a batch in 3D
        (9 in 2D). Larger batches mainly reduce the number of kernel launches,
        which matters only for small grids.

        Parameters
        ----------
        field_batch_size : int, 'Auto' or None
            Number of fields per batch. 'Auto' takes as many fields as fit in
            about half a million grid points (at least one), and None processes
            all fields at once.

        Raises
        ------
        ValueError
            If the batch size is not positive.
        """
        if isinstance(field_batch_size, str):
            if field_batch_size.lower() != 'auto':
                raise ValueError(f"field_batch_size must be a positive integer, 'Auto' or None, got {field_batch_size}")
            self._field_batch_size = 'Auto'
            return
        if field_batch_size is not None and int(field_batch_size) < 1:
            raise ValueError(f"field_batch_size must be a positive integer, 'Auto' or None, got {field_batch_size}")
        self._field_batch_size = None if field_batch_size is None else int(field_batch_size)

# =====================================================================================

    def get_field_batch_size(self) -> Optional[int]:
        """
        Get the number of level set fields processed together.

        Returns
        -------
        field_batch_size : int, 'Auto' or None
            Number of fields per batch, 'Auto' if it follows from the grid size,
            None if all fields are processed at once.
        """
        return self._field_batch_size

# =====================================================================================

    def _get_field_batches(self, indices: np.ndarray) -> List[np.ndarray]:
        """
        Split field indices into batches of at most `field_batch_size` fields.
        """
        if indices.size == 0:
            return []
        if self._field_batch_size is None:
            b = indices.size
        elif self._field_batch_size == 'Auto':
            b = max(1, (1 << 19) // int(np.prod(self._ndiv)))
        else:
            b = self._field_batch_size
        return [indices[i:i + b] for i in range(0, indices.size, b)]

# =====================================================================================

    def set_contact_condition(self, contact_condition: str) -> None:
        """
        Set the condition where interfaces between mobile domains meet immobile domains.

        Parameters
        ----------
        contact_condition : str
            'Neumann' extends every mobile level set into the immobile domains,
            constant along the normal of the immobile surface, which is a
            homogeneous Neumann condition (zero normal derivative). Interfaces
            then meet immobile surfaces at 90 degrees, which is the equilibrium
            angle when both mobile domains have the same interface energy against
            the immobile domain. 'Pinned' holds the mobile level sets inside the
            immobile domains at fixed values (a Dirichlet condition), so the lines
            where interfaces meet immobile surfaces stay in place. The fixed values
            are those of the fields inside the immobile domains when the condition
            first acts after `set_phi()`. To pin interfaces at chosen positions,
            continue the mobile domains into the immobile domains with the
            `pinned_labels` argument of `do_sdf()`. 'None' applies no condition.
            The case is ignored.
        """
        cc = {'neumann': 'Neumann', 'pinned': 'Pinned', 'none': 'None'}.get(str(contact_condition).lower())
        if cc is None:
            raise ValueError("contact_condition must be 'Neumann', 'Pinned' or 'None'")
        self._contact_condition = cc
        self._pinned_values = None

# =====================================================================================

    def _get_contact_cache(self):
        """
        Mask of immobile regions and the unit normal pointing into them, cached
        since immobile level sets do not change.
        """
        if self._contact_cache is None:
            imm = np.flatnonzero(~self._field_mobile)
            if imm.size == 0:
                self._contact_cache = (None, None)
            else:
                phi_s = torch.max(self._phi_d[torch.as_tensor(imm, device=self._device)], dim=0).values
                grad = self.get_gradient(phi_s)
                norm = torch.sqrt(torch.clamp(sum(g * g for g in grad), min=1.0e-24))
                normal_in = [g / norm for g in grad]
                self._contact_cache = (phi_s > 0, normal_in)
        return self._contact_cache

# =====================================================================================

    def _get_pinned_values(self):
        """
        Flat indices of immobile grid points and the values of all fields there,
        captured from the current fields on first use.
        """
        if self._pinned_values is None:
            mask, _ = self._get_contact_cache()
            if mask is None:
                return None
            idx = torch.nonzero(mask.reshape(-1)).reshape(-1)
            vals = self._phi_d.reshape(self._phi_d.shape[0], -1)[:, idx].clone()
            self._pinned_values = (idx, vals)
        return self._pinned_values

# =====================================================================================

    def _apply_pinning(self, u: Optional[torch.Tensor] = None, batch: Optional[np.ndarray] = None) -> None:
        """
        Reset mobile level sets inside immobile regions to their pinned values (in
        place), for the fields in `batch` of the tensor `u` or for all mobile fields.
        """
        if self._contact_condition != 'Pinned':
            return
        pv = self._get_pinned_values()
        if pv is None:
            return
        idx, vals = pv
        if u is None:
            batch = np.flatnonzero(self._field_mobile)
            for k in batch:
                self._phi_d[int(k)].view(-1)[idx] = vals[int(k)]
            return
        flat = u.view(u.shape[0], -1)
        for j, k in enumerate(batch):
            flat[j, idx] = vals[int(k)]

# =====================================================================================

    def _apply_contact_condition(self, u: torch.Tensor, batch: Optional[np.ndarray] = None) -> None:
        """
        Apply the contact condition to mobile level sets in immobile regions (in place).

        With 'Neumann', the fields are extended constant along the normal of the
        immobile surface. The extension equation `q_tau + n . grad q = 0`, with
        `n` pointing into the immobile region, is solved by upwind differences in
        a layer a few grid spacings deep. With 'Pinned', the fields are reset to
        their pinned values.
        """
        if self._contact_condition == 'Pinned':
            self._apply_pinning(u, batch)
            return
        if self._contact_condition != 'Neumann':
            return
        mask, normal_in = self._get_contact_cache()
        if mask is None:
            return
        dtau = 0.5 / float(np.sum(1.0 / self._ddiv))
        n_iter = int(np.ceil(4.0 * float(np.max(self._ddiv)) / dtau))
        for _ in range(n_iter):
            adv = torch.zeros_like(u)
            for a in range(self._ndim):
                na = normal_in[a]
                adv.add_(torch.where(na > 0, na * self.get_dminus(u, a), na * self.get_dplus(u, a)))
            u.sub_(dtau * adv * mask)

# =====================================================================================

    def set_phi(self, phi: Union[np.ndarray, torch.Tensor]) -> None:
        """
        Set the level set fields.

        If no domains have been registered by `do_sdf()`, each field is taken as
        one mobile domain with IDs 1, 2, 3 and so on.

        Parameters
        ----------
        phi : ndarray or torch.Tensor, shape (n_fields, *ndiv)
            Level set fields, positive inside.

        Raises
        ------
        ValueError
            If the shape does not match the grid or the registered domains.
        """
        if tuple(phi.shape[1:]) != tuple(self._ndiv) or len(phi.shape) != self._ndim + 1:
            raise ValueError(f"phi must have shape (n_fields, {', '.join(str(n) for n in self._ndiv)}), got {tuple(phi.shape)}")
        n_fields = phi.shape[0]
        if self._domain_ids is None:
            self._domain_ids    = np.arange(1, n_fields + 1)
            self._domain_field  = np.arange(n_fields)
            self._domain_mobile = np.ones(n_fields, dtype=bool)
        elif int(self._domain_field.max()) + 1 != n_fields:
            raise ValueError(f"phi has {n_fields} fields but the registered domains use {int(self._domain_field.max()) + 1}")
        self._phi_d = self.to_device(phi)
        self._junction_weights = None
        self._invalidate_stored_maps()
        self._contact_cache = None
        self._pinned_values = None
        self._update_field_mobile()

# =====================================================================================

    def get_phi(self) -> np.ndarray:
        """
        Get the level set fields.

        Returns
        -------
        phi : ndarray, shape (n_fields, *ndiv)
            Host copy of the level set fields.
        """
        return self.to_host(self._phi_d)

# =====================================================================================

    def get_phi_max(self) -> np.ndarray:
        """
        Get the maximum over all level set fields.

        The result is positive almost everywhere and close to zero along the
        interface network, which makes it convenient for visualizing grain
        boundaries.

        Returns
        -------
        phi_max : ndarray, shape ndiv
            Maximum of all fields at each grid point.
        """
        return self.to_host(torch.max(self._phi_d, dim=0).values)

# =====================================================================================

    def set_domain_mobile(self, domain_id: int, mobile: bool) -> None:
        """
        Set whether the level set of a domain is evolved or immobile.

        Parameters
        ----------
        domain_id : int
            Domain ID.
        mobile : bool
            True if the level set is evolved, False if it is immobile.

        Raises
        ------
        ValueError
            If the domain is unknown or if the change would leave a field with
            both mobile and immobile domains.
        """
        i = np.flatnonzero(self._domain_ids == domain_id)
        if i.size == 0:
            raise ValueError(f"Unknown domain ID {domain_id}")
        self._domain_mobile[i[0]] = bool(mobile)
        self._contact_cache = None
        self._pinned_values = None
        self._update_field_mobile()

# =====================================================================================

    def get_domain_mobile(self) -> Dict[int, bool]:
        """
        Get the flag stating whether each domain is evolved (mobile) or immobile.

        Returns
        -------
        mobile : dict
            Maps domain ID to True (evolved) or False (immobile).
        """
        return {int(d): bool(m) for d, m in zip(self._domain_ids, self._domain_mobile)}

# =====================================================================================

    def _update_field_mobile(self) -> None:
        """
        Derive the mobile flag of each field from the flags of its domains.
        """
        n_fields = int(self._domain_field.max()) + 1
        field_mobile = np.zeros(n_fields, dtype=bool)
        for k in range(n_fields):
            flags = self._domain_mobile[self._domain_field == k]
            if flags.size and flags.all():
                field_mobile[k] = True
            elif flags.size and flags.any():
                raise ValueError(f"Field {k} holds both mobile and immobile domains. Use coloring with immobile_ids so that they get separate fields.")
        self._field_mobile = field_mobile

# =====================================================================================

    def get_stable_dtime(self) -> float:
        """
        Get the automatic time step for explicit integration.

        The forward Euler stability limit of the central difference Laplacian,
        `dt (sum_k 2 mu gamma / h_k^2) <= 1` (Osher and Fedkiw 2003, eq. 4.7), is
        multiplied by the safety factor `cfl`. With stored energy, the rate
        `max |mu (E_b - E_a)| / h` of the upwind normal motion (eq. 6.2 of the
        same book) is added, and with a velocity field the rate
        `sum_k max |u_k| / h_k` of the advection (eq. 3.10 of the same book),
        evaluated at the current time.

        Returns
        -------
        dtime : float
            Automatic time step, infinite if nothing limits it (zero
            mobility and zero velocity).
        """
        mg = self._get_reduced_mobility()
        mg_max = float(torch.max(mg)) if isinstance(mg, torch.Tensor) else float(mg)
        rate = sum(2.0 * mg_max / h ** 2 for h in self._ddiv)
        if self._stored_maps is not None:
            rate += self._stored_maps['vmax'] / float(np.min(self._ddiv))
        velocity = self.get_velocity()
        if velocity is not None:
            for u, h in zip(velocity, self._ddiv):
                umax = float(torch.max(torch.abs(u))) if isinstance(u, torch.Tensor) else abs(u)
                rate += umax / float(h)
        return self._cfl / rate if rate > 0.0 else float('inf')

# =====================================================================================

    def _get_rhs(self, phi: torch.Tensor) -> torch.Tensor:
        """
        Right hand side of the level set evolution for mobile fields.
        """
        mg = self._get_reduced_mobility()
        if not isinstance(mg, torch.Tensor) and mg == 0.0:
            return torch.zeros_like(phi)                    # pure advection
        if self._anisotropy_form == 'Stiffness' and self._ndim == 3 and self._stiffness_d is not None:
            return self.get_stiffness_flow_term(phi, self._stiffness_d).mul_(self._interface_mobility)
        if self._curvature_form == 'Laplacian':
            term = self.get_laplacian(phi)
        else:
            term = self.get_curvature_flow_term(phi)
        rhs = term.mul_(mg)
        if self._anisotropy_form == 'Gradient' and isinstance(self._interface_energy, torch.Tensor):
            if self._energy_grad_d is None:
                self._energy_grad_d = self.get_gradient(self._interface_energy)
            for g_gamma, g_phi in zip(self._energy_grad_d, self.get_gradient(phi)):
                rhs.sub_(self._interface_mobility * g_gamma * g_phi)
        return rhs

# =====================================================================================

    def _get_delta_smoothed(self, f: torch.Tensor, width: float) -> torch.Tensor:
        """
        Smoothed Dirac delta function, `(1 + cos(pi f/width))/(2 width)` for `|f| < width`.
        """
        return torch.where(torch.abs(f) < width, (1.0 + torch.cos(np.pi * f / width)) / (2.0 * width), torch.zeros_like(f))

# =====================================================================================

    def _get_constraint_residual(self) -> torch.Tensor:
        """
        Residual `S = sum_j H(phi_j) - 1` over the mobile fields, zero inside immobile domains.

        S is positive in overlaps and negative in voids. The smoothed Heaviside
        function has a half width of one grid spacing.
        """
        width = float(np.min(self._ddiv))
        res = torch.full(self._phi_d.shape[1:], -1.0, dtype=self._dtype_gpu, device=self._device)
        in_immobile = torch.zeros(self._phi_d.shape[1:], dtype=torch.bool, device=self._device)
        for k in range(self._phi_d.shape[0]):
            if self._field_mobile[k]:
                res.add_(self.get_heaviside_smoothed(self._phi_d[k], width))
            else:
                in_immobile |= self._phi_d[k] > 0
        return torch.where(in_immobile, torch.zeros_like(res), res)

# =====================================================================================

    def set_domain_source_weights(self, weights: Dict[int, float]) -> None:
        """
        Set per domain weights of the 'Source' interaction correction.

        The source term of domain i is `-w_i Lambda (sum_j H(phi_j) - 1)`, with
        `Lambda = source_strength sqrt(mu gamma / dt)` (Li and Bernacki 2025,
        2026). Unequal weights encode unequal interface energies at junctions.
        For a T junction with energy ratio R between the two branches, Li and
        Bernacki found the weight ratio `1/(2R - 1)` to reproduce the
        equilibrium angles. Domains without a given weight keep the weight 1.
        With an interface energy function, the weights near junctions are by
        default computed from the local pair energies (`junction_weighting`,
        see `get_junction_weights()`). Weights set here multiply those.

        Parameters
        ----------
        weights : dict
            Maps domain ID to weight.
        """
        w = np.ones(self._domain_ids.size)
        for d, val in weights.items():
            i = np.flatnonzero(self._domain_ids == d)
            if i.size:
                w[i[0]] = float(val)
        self._source_weights = w
        self._source_weight_maps = None

# =====================================================================================

    def _get_source_weight_maps(self):
        """
        Per field weights of the source term, a float per field or, for fields
        holding domains with different weights, a map giving each point the
        weight of the nearest domain of the field.
        """
        if self._source_weights is None:
            return None
        if self._source_weight_maps is not None and len(self._source_weight_maps) == self._phi_d.shape[0]:
            return self._source_weight_maps
        maps = []
        domain_map = None
        for k in range(self._phi_d.shape[0]):
            in_k = self._domain_field == k
            wk = self._source_weights[in_k]
            if wk.size == 0 or np.allclose(wk, wk[0]):
                maps.append(float(wk[0]) if wk.size else 1.0)
                continue
            if domain_map is None:
                domain_map = self.get_domain_map()
            region = np.isin(domain_map, self._domain_ids[in_k])
            _, inds = ndi.distance_transform_edt(~region, return_indices=True)
            nearest = domain_map[tuple(inds)]
            lookup = dict(zip(self._domain_ids[in_k], wk))
            maps.append(self.to_device(np.vectorize(lambda d: lookup.get(int(d), 1.0))(nearest)))
        self._source_weight_maps = maps
        return maps

# =====================================================================================

    def _eval_pair_function(self, fn: Callable, a: np.ndarray, b: np.ndarray, n: np.ndarray,
                            on_device: bool = False, index: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Evaluate an interface energy or mobility function `fn(domain_a, domain_b, normal)`.

        If the function never reads its normal argument, it is evaluated once
        for each distinct pair of domains and the values are spread to all
        points. Otherwise it is evaluated at every point. With `on_device`, the
        function receives torch tensors on the computing device. A function
        given with a scalar field receives the field values at the grid points
        `index` (flat indices) as a fourth argument.
        """
        a = np.asarray(a)
        b = np.asarray(b)
        n = np.asarray(n)
        field = self._energy_field if fn is self._energy_fn else (self._mobility_field if fn is self._mobility_fn else None)
        u = None
        if field is not None:
            if index is None:
                raise RuntimeError("the grid points are needed to pass the field to the function")
            u = self.get_scalar_field(field).get_value_device().reshape(-1)[
                torch.as_tensor(np.asarray(index), dtype=torch.int64, device=self._device)]
            u = u.double() if on_device else u.double().cpu().numpy()

        def call(aa, bb, nn):
            if on_device:
                dev = self._device
                args = [torch.as_tensor(aa, dtype=torch.int64, device=dev), torch.as_tensor(bb, dtype=torch.int64, device=dev),
                        torch.as_tensor(nn, dtype=torch.float64, device=dev)]
                out = fn(*args) if u is None else fn(*args, u)
                out = out.detach().double().cpu().numpy() if isinstance(out, torch.Tensor) else out
            else:
                out = fn(aa, bb, nn) if u is None else fn(aa, bb, nn, u)
            return np.asarray(out, dtype=float) * np.ones(aa.size)

        if u is None and a.size > 64 and not _reads_argument(fn, 2):
            key = a.astype(np.int64) * (int(max(a.max(), b.max())) + 1) + b
            _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
            return call(a[first], b[first], n[first])[inverse.reshape(-1)]
        return call(a, b, n)

# =====================================================================================

    def get_junction_weights(self) -> Optional[Dict[str, np.ndarray]]:
        """
        Source term weights near junctions, from the local interface energies.

        At a junction between domains a, b and c, the pair energies are split
        into domain energies, `e_a = (gamma_ab + gamma_ac - gamma_bc)/2` and so
        on, such that `gamma_ab = e_a + e_b` (Zhao et al. 1996). The 'Source'
        correction then gives each domain the weight `w_a = e_mean/e_a`, where
        `e_mean` is the mean of the three. For a T junction this is the weight
        ratio `1/(2R - 1)` that Li and Bernacki found to give the equilibrium
        angles. The weights act at grid points where the third largest level
        set is above `-junction_width` grid spacings (by default the band width)
        and are blended to 1 with the distance to the third domain. Domain energies below 0.1 `e_mean`,
        which occur close to wetting, are raised to 0.1 `e_mean`.

        Only used with an interface energy function, see
        `set_interface_energy()`. The pair energies are evaluated with the
        interface normal estimated from the two level sets.

        Returns
        -------
        weights : dict or None
            'index' (flat grid indices), 'field' (field index, shape (n, 3)),
            'domain' (domain IDs, shape (n, 3)) and 'weight' (shape (n, 3)) for
            the three largest fields at each point. None without an energy
            function or with fewer than three mobile fields.
        """
        mob = np.flatnonzero(self._field_mobile)
        if self._energy_fn is None or mob.size < 3:
            return None
        h = float(np.max(self._ddiv))
        band = self._get_band_distance()
        ell = band if self._junction_width is None else self._junction_width * h
        if band is not None:
            ell = min(ell, band)            # beyond the band the third field is not defined
        if ell is None:
            ell = 6.0 * h
        shape = self._phi_d.shape[1:]
        vals = [torch.full(shape, -float('inf'), dtype=self._dtype_gpu, device=self._device) for _ in range(3)]
        inds = [torch.full(shape, -1, dtype=torch.long, device=self._device) for _ in range(3)]
        for k in mob:
            v = self._phi_d[k]
            kk = torch.full_like(inds[0], int(k))
            for r in range(3):
                larger = v > vals[r]
                v_old, i_old = vals[r], inds[r]
                vals[r] = torch.where(larger, v, v_old)
                inds[r] = torch.where(larger, kk, i_old)
                v = torch.where(larger, v_old, v)
                kk = torch.where(larger, i_old, kk)
        zone = vals[2] > -ell
        P = torch.nonzero(zone.reshape(-1)).reshape(-1)
        if P.numel() == 0:
            return {'index': np.zeros(0, dtype=np.int64), 'field': np.zeros((0, 3), dtype=np.int64),
                    'domain': np.zeros((0, 3), dtype=np.int64), 'weight': np.zeros((0, 3))}
        fields = torch.stack([i.reshape(-1)[P] for i in inds], dim=1)
        values = torch.stack([v.reshape(-1)[P] for v in vals], dim=1)
        normals = torch.zeros((P.numel(), 3, self._ndim), dtype=self._dtype_gpu, device=self._device)
        for k in mob:
            rows, col = torch.nonzero(fields == int(k), as_tuple=True)
            if rows.numel() == 0:
                continue
            grad = self.get_gradient(self._phi_d[k])
            pts = P[rows]
            gk = torch.stack([g.reshape(-1)[pts] for g in grad], dim=1)
            del grad
            normals[rows, col] = -gk / torch.clamp(torch.linalg.norm(gk, dim=1, keepdim=True), min=1.0e-12)
        idx = P.cpu().numpy()
        f_np = fields.cpu().numpy()
        v_np = values.cpu().numpy().astype(float)
        n_np = normals.cpu().numpy().astype(float)

        # Domain of each of the three fields, found uphill along the field's gradient
        n_per_field = np.bincount(self._domain_field, minlength=self._phi_d.shape[0])
        single = np.full(self._phi_d.shape[0], -1, dtype=np.int64)
        for d, k in zip(self._domain_ids, self._domain_field):
            if n_per_field[k] == 1:
                single[k] = d
        dom = single[f_np]
        if np.any(dom < 0):
            dm = self.get_domain_map()
            field_of = np.full(int(self._domain_ids.max()) + 2, -1)
            field_of[self._domain_ids] = self._domain_field
            coords = np.array(np.unravel_index(idx, tuple(self._ndiv)))
            for r in range(3):
                todo = dom[:, r] < 0
                for t in (0.5, 1.0, 1.5, 2.5):
                    if not todo.any():
                        break
                    step = np.maximum(-v_np[:, r], 0.0) + t * h
                    q = []
                    for a in range(self._ndim):
                        qa = coords[a] + np.rint(-step * n_np[:, r, a] / self._ddiv[a]).astype(int)
                        n = int(self._ndiv[a])
                        q.append(np.mod(qa, n) if self._bc[a] == 'PERIODIC' else np.clip(qa, 0, n - 1))
                    dq = dm[tuple(q)]
                    hit = todo & (dq >= 0) & (field_of[np.clip(dq, 0, None)] == f_np[:, r])
                    dom[hit, r] = dq[hit]
                    todo &= ~hit
        ok = np.all(dom >= 0, axis=1)
        idx, f_np, v_np, n_np, dom = idx[ok], f_np[ok], v_np[ok], n_np[ok], dom[ok]

        # Pair energies with the interface normal estimated from the two level sets
        def pair_energy(r, s):
            n = n_np[:, r] - n_np[:, s]
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-12)
            return self._eval_pair_function(self._energy_fn, dom[:, r], dom[:, s], n, self._energy_on_device, idx)
        g01, g02, g12 = pair_energy(0, 1), pair_energy(0, 2), pair_energy(1, 2)
        e = np.stack([g01 + g02 - g12, g01 + g12 - g02, g02 + g12 - g01], axis=1) / 2.0
        e_mean = np.mean(e, axis=1, keepdims=True)
        e = np.maximum(e, 0.1 * e_mean)
        w = e_mean / e
        blend = 0.5 * (1.0 + np.cos(np.pi * np.clip(-v_np[:, 2] / ell, 0.0, 1.0)))
        w = 1.0 + blend[:, None] * (w - 1.0)
        return {'index': idx, 'field': f_np, 'domain': dom, 'weight': w}

# =====================================================================================

    def _get_junction_weight_maps(self):
        """
        Junction weights as sparse corrections `w - 1` per field, a list of
        (flat index, value) tensor pairs, or None.
        """
        if not self._junction_weighting or self._energy_fn is None:
            return None
        if self._junction_weights is not None:
            return self._junction_weights
        jw = self.get_junction_weights()
        if jw is None:
            return None
        maps = []
        for k in range(self._phi_d.shape[0]):
            sel = jw['field'] == k
            rows = np.flatnonzero(sel.any(axis=1))
            if rows.size == 0:
                maps.append(None)
                continue
            dw = (jw['weight'][sel] - 1.0)
            maps.append((torch.as_tensor(jw['index'][rows], device=self._device),
                         torch.as_tensor(dw, dtype=self._dtype_gpu, device=self._device)))
        self._junction_weights = maps
        return maps

# =====================================================================================

    def get_interface_neighbors(self, width: Optional[float] = None) -> Dict[str, np.ndarray]:
        """
        Identify the two domains on either side of the interface at grid points near interfaces.

        At every grid point within `width` of an interface between mobile
        domains, the own field is the one with the largest value. The neighbor
        field is chosen among the other fields with values above `-width` as the
        one whose outward normal is most nearly opposite to the own normal
        (Hallberg and Bulatov 2019). This works without modification at triple
        junctions, triple lines and quadruple points. The domains are then taken
        from the domain map at the point and at short steps along the normal.

        Parameters
        ----------
        width : float, optional
            Half width of the interface zone. Defaults to 1.5 grid spacings.

        Returns
        -------
        neighbors : dict
            'index' (flat grid indices), 'domain_a' (domain at the point),
            'domain_b' (domain across the interface) and 'normal' (unit normal
            pointing from domain_a into domain_b, shape (n, ndim)). The normal is
            that of `phi_a - phi_b`, computed from the own field and the
            neighbor field, so that both sides of an interface see the same
            normal.
        """
        return self._get_interface_neighbors(width)[0]

# =====================================================================================

    def _get_interface_neighbors(self, width: Optional[float] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """
        As `get_interface_neighbors()`, but also return the domain map it used.
        """
        h = float(np.max(self._ddiv))
        w = 1.5 * h if width is None else float(width)
        mob = np.flatnonzero(self._field_mobile)
        dev = self._device
        v1 = torch.full(self._phi_d.shape[1:], -float('inf'), dtype=self._dtype_gpu, device=dev)
        v2 = v1.clone()
        i1 = torch.full(v1.shape, -1, dtype=torch.int32, device=dev)
        i2 = i1.clone()
        for k in mob:
            v = self._phi_d[k]
            larger = v > v1
            second = (~larger) & (v > v2)
            v2 = torch.where(larger, v1, torch.where(second, v, v2))
            i2 = torch.where(larger, i1, torch.where(second, int(k), i2))
            v1 = torch.where(larger, v, v1)
            i1 = torch.where(larger, int(k), i1)
        del larger, second
        P = torch.nonzero((((v1 - v2) < 2.0 * w) & (v1 > -w)).reshape(-1)).reshape(-1)
        own = i1.reshape(-1)[P]
        neighbor = i2.reshape(-1)[P]
        del v1, v2, i1, i2

        # Normal of the own field, then the neighbor field with the most nearly opposite
        # normal, one field at a time so that memory scales with the number of points
        def normal_at(k, pts):
            g = torch.stack([gr.reshape(-1)[pts] for gr in self.get_gradient(self._phi_d[k])], dim=1)
            return -g / torch.clamp(torch.linalg.norm(g, dim=1, keepdim=True), min=1.0e-12)

        n_own = torch.zeros((P.numel(), self._ndim), dtype=self._dtype_gpu, device=dev)
        for k in mob:
            sel = torch.nonzero(own == int(k)).reshape(-1)
            if sel.numel():
                n_own[sel] = normal_at(k, P[sel])
        best = torch.full((P.numel(),), float('inf'), dtype=self._dtype_gpu, device=dev)
        n_nb = torch.zeros_like(n_own)
        for k in mob:
            valid = (own != int(k)) & (self._phi_d[k].reshape(-1)[P] > -w)
            n_k = normal_at(k, P)
            dot = (n_own * n_k).sum(dim=1)
            better = valid & (dot < best)
            neighbor = torch.where(better, int(k), neighbor)
            best = torch.where(better, dot, best)
            n_nb = torch.where(better[:, None], n_k, n_nb)
        del best, valid, dot, better, n_k
        # Interface normal from both level sets, the normal of phi_a - phi_b, which is the
        # same seen from either side and better defined near junctions than one normal alone
        n_sym = n_own - n_nb
        n_sym = n_sym / torch.clamp(torch.linalg.norm(n_sym, dim=1, keepdim=True), min=1.0e-12)
        del n_nb

        # Domains at the point and across the interface, sampled from the domain map
        # at short steps along the normal
        dm = self.get_domain_map()
        dm_flat = torch.as_tensor(dm, device=dev).reshape(-1)
        field_of = np.full(int(self._domain_ids.max()) + 2, -1, dtype=np.int64)
        field_of[self._domain_ids] = self._domain_field
        field_of = torch.as_tensor(field_of, device=dev)
        dom_a = dm_flat[P].long()
        shape = [int(n) for n in self._ndiv]
        strides = [int(np.prod(shape[a + 1:])) for a in range(self._ndim)]
        coords = [torch.div(P, strides[a], rounding_mode='floor').remainder_(shape[a]) for a in range(self._ndim)]
        n64 = n_own.double()
        del n_own
        samples = []
        for t in (1.0, 1.5, 2.0, 2.5):
            flat = torch.zeros_like(P)
            for a in range(self._ndim):
                qa = coords[a] + torch.round(t * h * n64[:, a] / float(self._ddiv[a])).long()
                qa = qa.remainder(shape[a]) if self._bc[a] == 'PERIODIC' else qa.clamp(0, shape[a] - 1)
                flat.add_(qa * strides[a])
            samples.append(dm_flat[flat].long())
        del coords, flat
        dom_b = torch.full_like(dom_a, -1)
        for dq in samples:
            hit = (dom_b < 0) & (dq >= 0) & (dq != dom_a) & (field_of[dq.clamp(min=0)] == neighbor.long())
            dom_b = torch.where(hit, dq, dom_b)
        for dq in samples:
            hit = (dom_b < 0) & (dq >= 0) & (dq != dom_a)
            dom_b = torch.where(hit, dq, dom_b)
        ok = (dom_a >= 0) & (dom_b >= 0)
        return {'index': P[ok].cpu().numpy(), 'domain_a': dom_a[ok].cpu().numpy(), 'domain_b': dom_b[ok].cpu().numpy(),
                'normal': n_sym.double()[ok].cpu().numpy()}, dm

# =====================================================================================

    def _extend_to_grid(self, nearest: torch.Tensor, values: np.ndarray) -> torch.Tensor:
        """
        Extend values given at interface points to the whole grid.

        `nearest` holds, at every grid point, the position of the nearest
        interface point (from `_get_nearest_map()`). Every grid point takes the
        value of that point, after which `property_smoothing` passes of neighbor
        averaging are applied.
        """
        field = self.to_device(np.asarray(values, dtype=float))[nearest]
        for _ in range(self._property_smoothing):
            avg = torch.zeros_like(field)
            for a in range(self._ndim):
                avg.add_(self.get_shifted(field, a, 1) + self.get_shifted(field, a, -1))
            field = 0.5 * field + 0.5 * avg / (2 * self._ndim)
        return field

# =====================================================================================

    def _get_stiffness_tensor(self, near: torch.Tensor, a: np.ndarray, b: np.ndarray, n: np.ndarray,
                              gamma: np.ndarray, on_device: bool, index: Optional[np.ndarray] = None) -> tuple:
        """
        3D interface stiffness tensor `gamma P + Hess gamma` at the interface points, extended to the grid.

        The Hessian of the energy on the unit sphere of normals is found by
        central differences along great circles through the normal, in two
        tangent directions and the two diagonals between them. Eigenvalues
        below `0.05 gamma`, where the anisotropy makes the problem ill posed, are
        raised to `0.05 gamma`. Returns the six Cartesian components (xx, yy, zz,
        xy, xz, yz) as one tensor and the largest eigenvalue, both on the grid,
        or None for both when the energy does not depend on the normal.
        """
        if not _reads_argument(self._energy_fn, 2):
            return None, None
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        # Tangent basis t1, t2 from the coordinate axis least aligned with n
        e = np.zeros_like(n)
        e[np.arange(n.shape[0]), np.argmin(np.abs(n), axis=1)] = 1.0
        t1 = e - np.sum(e * n, axis=1, keepdims=True) * n
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(n, t1)
        dth = 0.05
        c, s_ = np.cos(dth), np.sin(dth)

        def second(u):
            gp = self._eval_pair_function(self._energy_fn, a, b, c * n + s_ * u, on_device, index)
            gm = self._eval_pair_function(self._energy_fn, a, b, c * n - s_ * u, on_device, index)
            return (gp - 2.0 * gamma + gm) / dth ** 2

        h11 = second(t1)
        h22 = second(t2)
        h12 = 0.5 * (second((t1 + t2) / np.sqrt(2.0)) - second((t1 - t2) / np.sqrt(2.0)))
        s11, s22, s12 = gamma + h11, gamma + h22, h12
        # Eigenvalues of the 2x2 tangent tensor, raised to 0.05 gamma where small or negative
        mean = 0.5 * (s11 + s22)
        rad = np.sqrt((0.5 * (s11 - s22)) ** 2 + s12 ** 2)
        lam1, lam2 = mean + rad, mean - rad
        floor = 0.05 * gamma
        low = lam2 < floor
        if np.any(low):
            print(f"Warning: negative or small interface stiffness at {int(low.sum())} points was raised to 0.05 gamma (the anisotropy makes the problem ill posed there)")
            ang = 0.5 * np.arctan2(2.0 * s12, s11 - s22)          # direction of the largest eigenvalue
            v1 = np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2
            v2 = -np.sin(ang)[:, None] * t1 + np.cos(ang)[:, None] * t2
            lam1, lam2 = np.maximum(lam1, floor), np.maximum(lam2, floor)
            t1, t2 = v1, v2
            s11, s22, s12 = lam1, lam2, np.zeros_like(lam1)
        comps = []
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            comps.append(s11 * t1[:, i] * t1[:, j] + s22 * t2[:, i] * t2[:, j]
                         + s12 * (t1[:, i] * t2[:, j] + t2[:, i] * t1[:, j]))
        tensor = torch.stack([self._extend_to_grid(near, v).to(self._dtype_gpu) for v in comps])
        return tensor, self._extend_to_grid(near, lam1)

# =====================================================================================

    def _get_nearest_map(self, index: np.ndarray) -> torch.Tensor:
        """
        For every grid point, the position in `index` (flat grid indices) of the nearest listed point.

        On GPUs the points are found on the device by jump flooding
        (`_get_nearest_index_device()`), on CPUs by the exact Euclidean distance
        transform of SciPy (`_get_nearest_index()`), which is faster there.
        Distances use the grid spacings. Returns a device tensor with the shape
        of the grid.
        """
        if self._device.type == 'cuda':
            return self._get_nearest_index_device(index)
        return torch.as_tensor(self._get_nearest_index(index), device=self._device)

# =====================================================================================

    def _get_nearest_index(self, index: np.ndarray) -> np.ndarray:
        """
        For every grid point, the position in `index` (flat grid indices) of the nearest listed point.

        Exact Euclidean distance transform on the host. Periodic axes are honored
        within a padding of the band width (or six grid spacings). The result has
        the shape of the grid.
        """
        pos = np.full(int(np.prod(self._ndiv)), -1, dtype=np.int64)
        pos[index] = np.arange(len(index))
        pos = pos.reshape(tuple(self._ndiv))
        pads = self._get_pad_width(self._get_band_distance() or 6.0 * float(np.max(self._ddiv)))
        if any(p[0] for p in pads):
            pos = np.pad(pos, pads, mode='wrap')
        _, inds = ndi.distance_transform_edt(pos < 0, sampling=[float(d) for d in self._ddiv], return_indices=True)
        out = self._crop(pos[tuple(inds)], pads)
        return out.astype(np.int32) if len(index) < 2 ** 31 else out

# =====================================================================================

    def _get_nearest_index_device(self, index: np.ndarray, slab_points: int = 1 << 20) -> torch.Tensor:
        """
        For every grid point, the position in `index` (flat grid indices) of the nearest listed point, on the device.

        Jump flooding (Rong and Tan 2006). Every grid point keeps the
        displacement, in grid steps, to the nearest listed point found so far
        and the squared distance to it. In passes with steps k = 2^m, ..., 2, 1,
        every point is offered the point found by its neighbors at distance k,
        here one axis at a time, and a last pass over all 3^d - 1 neighbors at
        distance 1 removes most remaining errors. Periodic axes wrap, so the
        displacement is the shortest periodic one. In tests against the exact
        transform, the chosen point was farther away than the nearest one at
        0.2 percent of the points or fewer, and by at most 0.3 grid spacings.
        Memory is d small integer fields and one float field, plus slabs of
        `slab_points` points.

        Returns an int32 device tensor (int64 for more than 2^31 points) with
        the shape of the grid.
        """
        shape = tuple(int(n) for n in self._ndiv)
        nd = self._ndim
        dev = self._device
        periodic = [bc == 'PERIODIC' for bc in self._bc]
        h2 = [float(d) ** 2 for d in self._ddiv]
        itype = torch.int16 if max(shape) < 2 ** 15 else torch.int32
        disp = [torch.zeros(shape, dtype=itype, device=dev) for _ in range(nd)]
        best = torch.full(shape, float('inf'), dtype=torch.float32, device=dev)
        index = np.asarray(index, dtype=np.int64)
        idx_d = torch.as_tensor(index, device=dev)
        best.view(-1)[idx_d] = 0.0

        def pieces(n, s, per):
            # (destination start, source start, length) along one axis for the source p + s
            if per:
                s %= n
                return [(0, 0, n)] if s == 0 else [(0, s, n - s), (n - s, 0, s)]
            if s == 0:
                return [(0, 0, n)]
            if abs(s) >= n:
                return []
            return [(0, s, n - s)] if s > 0 else [(-s, 0, n + s)]

        def offer(o):
            for combo in itertools.product(*[pieces(shape[a], o[a], periodic[a]) for a in range(nd)]):
                lens = [c[2] for c in combo]
                chunk = max(1, slab_points // max(1, int(np.prod(lens[1:]))))
                for r in range(0, lens[0], chunk):
                    m = min(chunk, lens[0] - r)
                    dst = (slice(combo[0][0] + r, combo[0][0] + r + m),) + tuple(slice(c[0], c[0] + c[2]) for c in combo[1:])
                    src = (slice(combo[0][1] + r, combo[0][1] + r + m),) + tuple(slice(c[1], c[1] + c[2]) for c in combo[1:])
                    cand = [disp[a][src] + o[a] if o[a] else disp[a][src].clone() for a in range(nd)]
                    d2 = cand[0].float().square_().mul_(h2[0])
                    for a in range(1, nd):
                        d2.add_(cand[a].float().square_().mul_(h2[a]))
                    d2.masked_fill_(torch.isinf(best[src]), float('inf'))
                    bd = best[dst]
                    better = d2 < bd
                    bd.copy_(torch.where(better, d2, bd))
                    for a in range(nd):
                        dd = disp[a][dst]
                        dd.copy_(torch.where(better, cand[a], dd))

        k = 1 << max(0, int(np.ceil(np.log2(max(shape)))) - 1)
        while k >= 1:
            for a in range(nd):
                for sgn in (1, -1):
                    o = [0] * nd
                    o[a] = sgn * k
                    offer(o)
            k //= 2
        for o in itertools.product((-1, 0, 1), repeat=nd):
            if any(o):
                offer(list(o))
        del best

        # Flat index of the chosen points, then their positions in `index`
        perm = None
        if index.size > 1 and np.any(np.diff(index) < 0):
            perm = np.argsort(index, kind='stable')
            idx_d = idx_d[torch.as_tensor(perm, device=dev)]
            perm = torch.as_tensor(perm, device=dev)
        strides = [int(np.prod(shape[a + 1:])) for a in range(nd)]
        out = torch.empty(shape, dtype=torch.int32 if index.size < 2 ** 31 else torch.int64, device=dev)
        chunk = max(1, slab_points // max(1, int(np.prod(shape[1:]))))
        for r in range(0, shape[0], chunk):
            m = min(chunk, shape[0] - r)
            flat = None
            for a in range(nd):
                c = torch.arange(r, r + m, device=dev) if a == 0 else torch.arange(shape[a], device=dev)
                c = c.view([-1 if b == a else 1 for b in range(nd)]) + disp[a][r:r + m].long()
                if periodic[a]:
                    c = c.remainder(shape[a])
                c = c * strides[a]
                flat = c if flat is None else flat + c
            p = torch.searchsorted(idx_d, flat.reshape(-1))
            if perm is not None:
                p = perm[p]
            out[r:r + m] = p.reshape(flat.shape).to(out.dtype)
        return out

# =====================================================================================

    def do_property_update(self) -> None:
        """
        Evaluate interface energy and mobility fields from their functions.

        The domains on either side of the interfaces are identified by
        `get_interface_neighbors()`. The energy and mobility functions given to
        `set_interface_energy()` and `set_interface_mobility()` are evaluated at
        the interface points and extended to the whole grid, and so are the
        stored energy differences given by `set_stored_energy()`. With the
        'Stiffness' form, the interface stiffness is evaluated as well (a tensor in 3D), by finite
        differences of the energy with respect to the inclination angle. Call it
        at regular intervals, for example together with `do_reinitialization()`.
        It is called automatically by `do_step_update()` when the fields are
        missing.
        """
        if self._energy_fn is None and self._mobility_fn is None and self._stored_energy is None:
            self._properties_valid = True
            return
        if self._verbose:
            tstart = time.time()
        nb, dm = self._get_interface_neighbors()
        a, b, n, idx = nb['domain_a'], nb['domain_b'], nb['normal'], nb['index']
        if idx.size == 0:
            self._stored_maps = None
            self._properties_valid = True
            return
        near = self._get_nearest_map(idx)                # found once, used by every property
        if self._mobility_fn is not None:
            self._property_base.pop('mobility', None)
            self._interface_mobility = self._extend_to_grid(near, self._eval_pair_function(self._mobility_fn, a, b, n, self._mobility_on_device, idx))
        if self._energy_fn is not None:
            self._junction_weights = None
            on_dev = self._energy_on_device
            for key in ('energy', 'stiffness', 'stiffness_max'):
                self._property_base.pop(key, None)
            gamma = self._eval_pair_function(self._energy_fn, a, b, n, on_dev, idx)
            self._interface_energy = self._extend_to_grid(near, gamma)
            self._energy_grad_d = None
            if self._anisotropy_form == 'Stiffness' and self._ndim == 3:
                self._stiffness_d, self._stiffness_max_d = self._get_stiffness_tensor(near, a, b, n, gamma, on_dev, idx)
            elif self._anisotropy_form == 'Stiffness':
                dth = 0.05
                c, s_ = np.cos(dth), np.sin(dth)
                n_p = np.stack([c * n[:, 0] - s_ * n[:, 1], s_ * n[:, 0] + c * n[:, 1]], axis=1)
                n_m = np.stack([c * n[:, 0] + s_ * n[:, 1], -s_ * n[:, 0] + c * n[:, 1]], axis=1)
                stiffness = gamma + (self._eval_pair_function(self._energy_fn, a, b, n_p, on_dev, idx) - 2.0 * gamma
                                     + self._eval_pair_function(self._energy_fn, a, b, n_m, on_dev, idx)) / dth ** 2
                low = stiffness < 0.05 * gamma
                if np.any(low):
                    print(f"Warning: negative or small interface stiffness at {int(low.sum())} points was raised to 0.05 gamma (the anisotropy makes the problem ill posed there)")
                    stiffness = np.maximum(stiffness, 0.05 * gamma)
                self._stiffness_d = self._extend_to_grid(near, stiffness)
        if self._stored_energy is not None:
            self._stored_maps = self._get_stored_energy_maps(nb, near, dm)
        del near
        self._apply_field_factors()
        self._properties_valid = True
        if self._verbose:
            print(f'Property update at {idx.size} interface points: {time.time() - tstart:.3f} s')

# =====================================================================================

    def do_step_update(self) -> None:
        """
        Advance all mobile level set fields by one time step.

        The interfaces move by curvature, with local mobility and energy, by
        stored energy differences if these are set with `set_stored_energy()` and
        with a prescribed velocity field if one is set with `set_velocity_field()`. Immobile fields
        are not changed. The interaction correction and the reinitialization are
        separate calls, `do_interaction_correction()` and `do_reinitialization()`.
        The fields are processed in batches of `field_batch_size` fields to
        limit the temporary memory.

        Raises
        ------
        RuntimeError
            If no level set fields have been set.
        """
        if self._phi_d is None:
            raise RuntimeError("No level set fields set, call set_phi() first")
        if (self._energy_fn is not None or self._mobility_fn is not None or self._stored_energy is not None) \
                and not self._properties_valid:
            self.do_property_update()
        dt = self.get_dtime()
        if self._dtime is not None and self._dtime > self.get_stable_dtime() / self._cfl:
            print(f"Warning: dtime={self._dtime:.3e} exceeds the explicit stability limit {self.get_stable_dtime()/self._cfl:.3e}")
        stored = self._stored_maps is not None
        advect = self._velocity_static is not None or self._velocity_fn is not None
        pin_mask = self._get_contact_cache()[0] if self._contact_condition == 'Pinned' else None

        # Constraint residual S = sum_j H(phi_j) - 1 for the 'Source' and 'Lagrange' corrections
        method = self._correction_method
        mg = self._get_reduced_mobility()
        if method in ('SOURCE', 'LAGRANGE') and not isinstance(mg, torch.Tensor) and mg == 0.0:
            method = None                                   # both corrections act through the mobility
        residual = self._get_constraint_residual() if method in ('SOURCE', 'LAGRANGE') else None
        if method == 'SOURCE':
            mg = self._get_reduced_mobility()
            mg_max = float(torch.max(mg)) if isinstance(mg, torch.Tensor) else float(mg)
            source_scale = self._source_strength * np.sqrt(mg_max / dt)
            weight_maps = self._get_source_weight_maps()
            junction_maps = self._get_junction_weight_maps()
        q1 = q2 = 0.0
        width = float(np.min(self._ddiv))

        def rhs_fn(v, batch, first_stage, t_stage):
            nonlocal q1, q2
            r = self._get_rhs(v)
            if advect:
                r.sub_(self.get_advection_term(v, self.get_velocity(t_stage), self._advection_scheme))
            if pin_mask is not None:
                r.masked_fill_(pin_mask, 0.0)
            if stored:
                for j, k in enumerate(batch):
                    vel = self._get_stored_energy_velocity(k)
                    r[j].add_(vel * self.get_grad_norm_godunov(v[j], -vel))
            if method == 'LAGRANGE':
                if first_stage:
                    delta = self._get_delta_smoothed(v, width)
                    q1 += float((delta * (r / self._interface_mobility) * residual).sum())
                    q2 += float((delta * residual * residual).sum())
                r.sub_(self._interface_mobility * self._lambda * residual)
            elif method == 'SOURCE':
                for j, k in enumerate(batch):
                    w = 1.0 if weight_maps is None else weight_maps[k]
                    r[j].sub_(source_scale * w * residual)
                    if junction_maps is not None and junction_maps[k] is not None:
                        jidx, dw = junction_maps[k]
                        wj = w if not isinstance(w, torch.Tensor) else w.reshape(-1)[jidx]
                        r[j].view(-1).index_add_(0, jidx, -source_scale * wj * dw * residual.reshape(-1)[jidx])
            return r

        batches = list(self._get_field_batches(np.flatnonzero(self._field_mobile)))
        # A time dependent velocity is kept for all stage times only when several batches reuse it
        self._velocity_cache_size = 1 if len(batches) == 1 else 3
        t0 = self._time
        for batch in batches:
            contiguous = batch[-1] - batch[0] + 1 == batch.size
            if contiguous:
                u = self._phi_d[int(batch[0]):int(batch[-1]) + 1]   # view, updated in place
            else:
                index = torch.as_tensor(batch, device=self._device)
                u = self._phi_d[index]                              # copy, written back below
            self._apply_contact_condition(u, batch)
            # The stages are formed in place in the right hand side tensors, and u is updated in place
            if self._update_scheme == 'Euler':
                r = rhs_fn(u, batch, True, t0).mul_(dt)
                u.add_(r)                                           # u + dt L(u)
                del r
            elif self._update_scheme == 'RK2':
                u1 = rhs_fn(u, batch, True, t0).mul_(dt).add_(u)        # u1 = u + dt L(u)
                r = rhs_fn(u1, batch, False, t0 + dt).mul_(dt).add_(u1) # u1 + dt L(u1)
                del u1
                u.mul_(0.5).add_(r.mul_(0.5))                       # u/2 + (u1 + dt L(u1))/2
                del r
            else:
                u1 = rhs_fn(u, batch, True, t0).mul_(dt).add_(u)        # u1 = u + dt L(u)
                u2 = rhs_fn(u1, batch, False, t0 + dt).mul_(dt).add_(u1) # u1 + dt L(u1)
                del u1
                u2.mul_(0.25).add_(0.75 * u)                        # u2 = 3u/4 + (u1 + dt L(u1))/4
                r = rhs_fn(u2, batch, False, t0 + 0.5 * dt).mul_(dt).add_(u2) # u2 + dt L(u2)
                del u2
                u.div_(3.0).add_(r.mul_(2.0 / 3.0))                 # u/3 + 2(u2 + dt L(u2))/3
                del r
            if not contiguous:
                self._phi_d[index] = u
            del u
        if method == 'LAGRANGE':
            # Lagrange multiplier for the next step (Zhao et al. 1996, Hallberg and Bulatov 2019)
            self._lambda = q1 / q2 if q2 > 0 else 0.0
        self._time += dt
        self._step += 1

# =====================================================================================

    def do_reinitialization(self, method: Optional[str] = None, band_width: Optional[float] = None,
                            fields: Optional[Sequence[int]] = None) -> None:
        """
        Restore the signed distance property of all mobile level set fields.

        Parameters
        ----------
        method : str, optional
            'PDE' (reinitialization equation of Sussman, Smereka and Osher 1994,
            second order with subcell resolution after du Chéné, Min and Gibou 2008), 'FSM' (fast
            sweeping), 'FMM' (fast marching, scikit-fmm, CPU) or 'Brute' (exact
            distance to the extracted interface, 2D). Defaults to the
            configuration value `reinit_method`.
        band_width : float, optional
            Half width, in units of the largest grid spacing, of the band in which
            the signed distance property is restored. Values outside the band are
            clamped. Defaults to the configuration value `band_width`.
        fields : sequence of int, optional
            Indices of the fields to reinitialize. Defaults to all mobile fields.

        Notes
        -----
        Immobile level sets are not changed.

        Every reinitialization moves the zero contour slightly, while an
        explicit time step moves it by only about `0.1 h^2 kappa`.
        Reinitializing after every time step therefore changes the effective
        mobility. For a shrinking circle of radius 16 grid spacings with the
        default 'Full' curvature form, the area shrinkage rate was 1.7 percent
        too high with 'PDE' and 37 percent too high with the first order 'FSM'
        when reinitializing every step, and 0.2 and 3.4 percent too high when
        reinitializing every 20 steps. The 'Laplacian' form needs signed
        distance functions at every step and is more sensitive to this error
        (2.3 percent with 'PDE' and 15 percent with 'FSM' every 20 steps).
        """
        if self._phi_d is None:
            raise RuntimeError("No level set fields set, call set_phi() first")
        if self._verbose:
            tstart = time.time()
        method = self._reinit_method if method is None else str(method).upper()
        band = self._get_band_distance(band_width)
        targets = np.flatnonzero(self._field_mobile) if fields is None else [k for k in fields if self._field_mobile[k]]
        if method == 'PDE':
            # Fields are reinitialized together in groups of at most about 4 million grid points,
            # which reduces the number of kernel launches on small grids and bounds the memory
            per_group = max(1, (1 << 22) // int(np.prod(self._ndiv)))
            targets = list(targets)
            bshape = self._get_block_shape() if band is not None else None
            if bshape is not None:
                # Only blocks near the interfaces are iterated, so more fields fit in a group
                per_group = max(1, (1 << 24) // int(np.prod(self._ndiv)))
            for i in range(0, len(targets), per_group):
                group = targets[i:i + per_group]
                if bshape is not None and self._reinit_pde_blocks(group, band, bshape):
                    for k in group:
                        self._phi_d[k].clamp_(-band, band)
                    continue
                if len(group) == 1:
                    self._phi_d[group[0]] = self._reinit_pde(self._phi_d[group[0]], band)
                else:
                    index = torch.as_tensor(group, device=self._device)
                    self._phi_d[index] = self._reinit_pde(self._phi_d[index], band)
                if band is not None:
                    for k in group:
                        self._phi_d[k].clamp_(-band, band)
            targets = []
        for k in targets:
            if method == 'FSM':
                self._phi_d[k] = self._get_sdf_fsm(self._phi_d[k])
            elif method in ('FMM', 'BRUTE'):
                self._phi_d[k] = self.to_device(self.get_sdf_from_field(self._phi_d[k], method=method, band=band))
            else:
                raise ValueError("reinitialization method must be 'PDE', 'FSM', 'FMM' or 'Brute'")
            if band is not None:
                self._phi_d[k].clamp_(-band, band)
        self._apply_pinning()
        if self._verbose:
            print(f'Time for reinitialization ({method}): {time.time() - tstart:.3f} s')

# =====================================================================================

    @staticmethod
    def _minmod(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Minmod limiter, the argument of smallest magnitude if both have the same sign, else zero.
        """
        r = torch.where(torch.abs(a) < torch.abs(b), a, b)
        return r.masked_fill_(a * b <= 0, 0.0)

# =====================================================================================

    def _get_crossing_fraction(self, f0: torch.Tensor, f1: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Position of the zero between two neighboring grid values as a fraction of the grid spacing.

        The quadratic `p(t) = f0 + (f1 - f0) t + (c/2) t (t - 1)`, with `c` a limited
        second difference, is solved for its root in [0, 1] (du Chéné, Min and
        Gibou 2008). The roots are computed as `f0/q` and `q/a` with
        `q = -(b + sign(b) sqrt(b^2 - 4 a f0))/2`, which avoids cancellation when
        the quadratic term is small (as it is, up to rounding, for nearly flat
        interfaces in single precision) and tends to linear interpolation as
        `c` goes to zero. Linear interpolation is used where the quadratic has
        no root in the interval.
        """
        lin = f0 / (f0 - f1)
        a = 0.5 * c
        b = f1 - f0 - 0.5 * c
        disc = b * b - 4.0 * a * f0
        sq = torch.sqrt(torch.clamp(disc, min=0.0))
        q = -0.5 * (b + torch.where(b >= 0.0, sq, -sq))
        q_ok = q != 0.0
        safe_q = torch.where(q_ok, q, torch.ones_like(q))
        a_ok = a != 0.0
        safe_a = torch.where(a_ok, a, torch.ones_like(a))
        r_near = f0 / safe_q
        r_far = q / safe_a
        ok_near = q_ok & (r_near >= 0.0) & (r_near <= 1.0)
        ok_far = q_ok & a_ok & (r_far >= 0.0) & (r_far <= 1.0)
        quad = torch.where(ok_near, r_near, r_far)
        use_quad = (disc >= 0.0) & (ok_near | ok_far)
        return torch.where(use_quad, quad, lin)

# =====================================================================================

    @staticmethod
    def _padded_view(buf: torch.Tensor, lead: int, axis: int, start: int, length: int) -> torch.Tensor:
        """
        View of a padded field: the interior along all spatial axes except `axis`,
        where it covers `length` cells from padded index `start` (2 is the first
        interior cell).
        """
        sl = [slice(None)] * lead + [slice(2, s - 2) for s in buf.shape[lead:]]
        sl[lead + axis] = slice(start, start + length)
        return buf[tuple(sl)]

# =====================================================================================

    def _get_limited_second_differences(self, buf: torch.Tensor, lead: int, axis: int,
                                        scaled: bool = True) -> torch.Tensor:
        """
        Limited second differences of a padded field along an axis.

        Returns `L` with `L[j] = minmod(d2[j-1], d2[j])` for interior points
        `j = 0 .. n` along the axis, where `d2` is the undivided second
        difference, divided by `2h` if `scaled`. The limited differences toward
        the next and the previous neighbor are then `L[1:]` and `L[:-1]`, so
        each minmod is computed once.
        """
        m = buf.shape[lead + axis] - 4
        d = lead + axis
        d2 = self._padded_view(buf, lead, axis, 1, m + 2) * 2.0
        torch.sub(self._padded_view(buf, lead, axis, 2, m + 2), d2, out=d2)
        d2.add_(self._padded_view(buf, lead, axis, 0, m + 2))          # points -1 .. m
        lim = self._minmod(d2.narrow(d, 0, m + 1), d2.narrow(d, 1, m + 1))
        return lim.div_(2.0 * float(self._ddiv[axis])) if scaled else lim

# =====================================================================================

    def _reinit_pde(self, phi0: torch.Tensor, band: Optional[float], buf: Optional[torch.Tensor] = None,
                    fill=None, chunk: Optional[int] = None) -> torch.Tensor:
        """
        Second order reinitialization with subcell resolution (du Chéné, Min and Gibou 2008).

        Solves `phi_tau + S(phi0)(|grad phi| - 1) = 0` to steady state with Godunov
        upwinding of second order ENO one sided differences. At grid points next to
        the interface, the one sided difference across the interface uses the
        interface itself as the neighbor, with `phi = 0` at the subcell distance
        found by quadratic interpolation of `phi0`. The interface position is
        therefore fixed by `phi0`. Pseudo time steps are reduced locally in
        proportion to the subcell distance to keep the scheme stable. The
        iteration stops early when the largest update in the band falls below
        `1e-4 h dtau`, which makes frequent reinitialization of nearly signed
        distance fields cheap.

        The field is iterated in a buffer with two ghost layers per side, so that
        the neighbor values are views and not copies. The subcell distances are
        found once and kept only at the grid links that the interface crosses.
        With `use_compile`, each iteration runs as one compiled function.

        For blocks of fields (see `_reinit_pde_blocks()`), `buf` is a buffer with
        two ghost layers per block whose interior already holds `phi0`, and
        `fill(buf)` fills the ghost layers in place of the boundary conditions.
        With `chunk`, the compiled update is applied to that many blocks at a
        time, so that it is compiled for one shape only.
        """
        nd = self._ndim
        lead = phi0.dim() - nd
        n = list(phi0.shape[lead:])
        dtau = 0.5 / float(np.sum(1.0 / self._ddiv))
        if self._reinit_iterations is not None:
            n_iter = int(self._reinit_iterations)
        else:
            reach = band if band is not None else float(np.max(self._domain_size)) * 0.5
            n_iter = int(np.ceil(reach / dtau)) + 4

        if fill is None:
            def fill(b):
                self._fill_ghosts(b, lead, 2)
        if buf is None:
            buf = phi0.new_empty(list(phi0.shape[:lead]) + [v + 4 for v in n])
        core = buf[tuple([slice(None)] * lead + [slice(2, 2 + v) for v in n])]
        core.copy_(phi0)
        fill(buf)
        flat0 = phi0.reshape(-1)

        # Subcell crossings: flat index, padded flat index and fraction per axis and direction.
        # coef holds the local pseudo time step dtau min(1, theta) times sign(phi0).
        coef = torch.full_like(phi0, dtau)
        cf = coef.view(-1)
        pstride = buf.stride()
        offset = torch.zeros_like(flat0, dtype=torch.long)
        for d, v in enumerate(phi0.shape):
            k = torch.arange(v, device=phi0.device).reshape([-1] + [1] * (phi0.dim() - d - 1))
            offset = (offset.reshape(phi0.shape) + (k + (2 if d >= lead else 0)) * pstride[d]).reshape(-1)
        cross = []
        for a in range(nd):
            lim = self._get_limited_second_differences(buf, lead, a, scaled=False)
            links = []
            for step in (1, -1):
                nb = self._padded_view(buf, lead, a, 2 + step, n[a])
                idx = torch.nonzero((phi0 * nb < 0).reshape(-1)).reshape(-1)
                c_lim = lim.narrow(lead + a, 1 if step > 0 else 0, n[a]).reshape(-1)[idx]
                t = self._get_crossing_fraction(flat0[idx], nb.reshape(-1)[idx], c_lim)
                t = torch.clamp(t, min=1.0e-3)
                cf[idx] = torch.minimum(cf[idx], dtau * t)
                links.append((idx, offset[idx], t))
            cross.append(links)
            del lim
        del offset
        sgn = torch.sign(phi0)
        coef.mul_(sgn)
        tol = 1.0e-4 * float(np.min(self._ddiv)) * dtau
        in_band = torch.abs(phi0) < (band if band is not None else float('inf'))

        step_fn = self._get_compiled_reinit_update() if self._use_compile else None
        if step_fn is not None:
            band_f = in_band.to(phi0.dtype)
            global _COMPILED_APPLY_UPDATE
            if _COMPILED_APPLY_UPDATE is None:
                _COMPILED_APPLY_UPDATE = torch.compile(_apply_update, dynamic=True)
            apply_fn = _COMPILED_APPLY_UPDATE
        if step_fn is not None:
            hs = tuple(float(v) for v in self._ddiv)
            dense = []
            for a in range(nd):
                for idx, _, t in cross[a]:
                    th = torch.full_like(phi0, float('inf'))
                    th.view(-1)[idx] = t
                    dense.append(th)
            tps, tms = tuple(dense[0::2]), tuple(dense[1::2])
        for it in range(n_iter):
            if step_fn is not None:
                # Compiled step applied in place, over chunks of blocks when given
                upd_max = None
                size = buf.shape[0] if (chunk is None or lead == 0) else chunk
                for s in range(0, buf.shape[0] if lead > 0 else 1, size):
                    sl = slice(s, s + size) if lead > 0 else slice(None)
                    if lead > 0:
                        u, m = step_fn(buf[sl], coef[sl], tuple(x[sl] for x in tps), tuple(x[sl] for x in tms), hs, nd, lead, band_f[sl])
                        apply_fn(core[sl], u)
                    else:
                        u, m = step_fn(buf, coef, tps, tms, hs, nd, lead, band_f)
                        apply_fn(core, u)
                    del u
                    upd_max = m if upd_max is None else torch.maximum(upd_max, m)
                fill(buf)
                if it % 4 == 3 and float(upd_max) < tol:
                    break
                continue
            if step_fn is not None:
                update = step_fn(buf, coef, tps, tms, hs, nd, lead)
            else:
                update = self._get_reinit_update(buf, lead, coef, sgn, cross)
            core.sub_(update)
            fill(buf)
            # Stop early once the field has converged in the band (checked every 4 iterations)
            if it % 4 == 3 and float(torch.max(torch.abs(update) * in_band)) < tol:
                break
        return core.clone()

# =====================================================================================

    def _get_block_shape(self) -> Optional[List[int]]:
        """
        Block size along each axis for computations restricted to active blocks, or None.

        `block_size` (default None, dense computation) is the preferred edge
        length. Along each axis the divisor of the grid size closest to it is
        used. If an axis has no divisor between 4 and 4 times `block_size`, or
        the grid holds fewer than 8 blocks along every axis, None is returned
        and the computation stays dense.
        """
        b = self._block_size
        if b is None:
            return None
        shape = []
        for n in self._ndiv:
            n = int(n)
            divisors = [d for d in range(4, min(n, 4 * int(b)) + 1) if n % d == 0]
            if not divisors:
                return None
            shape.append(min(divisors, key=lambda d: (abs(d - int(b)), d)))
        if all(int(n) // s < 8 for n, s in zip(self._ndiv, shape)):
            return None
        return shape

# =====================================================================================

    def _get_active_blocks(self, fields: Sequence[int], bshape: List[int], band: float, reach: int = 2) -> torch.Tensor:
        """
        Blocks of each field that hold grid points within `reach` cells of a value inside the band.

        Returns a boolean tensor of shape (len(fields), *blocks per axis). The
        points that are not in an active block hold the clamped values +band or
        -band, as do the ghost cells of the active blocks taken from them.
        """
        nd = self._ndim
        nb = [int(n) // s for n, s in zip(self._ndiv, bshape)]
        act = []
        for k in fields:
            m = self._phi_d[k].abs() < band
            for a in range(nd):                                       # dilation by reach cells
                src = m.clone()
                for r in range(1, reach + 1):
                    if self._bc[a] == 'PERIODIC':
                        m |= torch.roll(src, r, a) | torch.roll(src, -r, a)
                    else:
                        n = int(self._ndiv[a])
                        m.narrow(a, r, n - r).logical_or_(src.narrow(a, 0, n - r))
                        m.narrow(a, 0, n - r).logical_or_(src.narrow(a, r, n - r))
            shape = []
            for a in range(nd):
                shape += [nb[a], bshape[a]]
            m = m.reshape(shape).permute(*range(0, 2 * nd, 2), *range(1, 2 * nd, 2)).reshape(nb + [-1])
            act.append(m.any(dim=-1))
        return torch.stack(act)

# =====================================================================================

    def _get_block_halo_map(self, fields: Sequence[int], active: torch.Tensor, bshape: List[int], width: int,
                            faces_only: bool = True):
        """
        Index map that fills the ghost cells of a batch of blocks from their neighbors.

        The blocks are the active blocks of `fields`, in the order of
        `torch.nonzero(active)`. Ghost cells of `width` layers take the value of
        the cell they correspond to after the boundary conditions are applied
        along each axis (wrapping for periodic axes, even reflection for mirror
        axes), as `_fill_ghosts()` does for whole fields. If that cell lies in an
        active block, its position in the batch is stored. Otherwise the value
        itself is stored, which is the clamped value of an inactive block and
        does not change.

        Returns the block coordinates (field position and block index per
        axis), the flat positions of the ghost cells within a padded block, the
        source positions in the flat batch extended by the constants, and the
        constants. With `faces_only`, only ghost cells outside the block along
        one axis are filled, which is all that stencils along the axes need.
        """
        nd = self._ndim
        dev = self._device
        nb = [int(n) // s for n, s in zip(self._ndiv, bshape)]
        pad = [s + 2 * width for s in bshape]
        vpad = int(np.prod(pad))
        coords = torch.nonzero(active)                                  # (n_blocks, 1 + nd)
        n_blocks = coords.shape[0]
        lookup = torch.full(active.shape, -1, dtype=torch.int64, device=dev)
        lookup[tuple(coords.T)] = torch.arange(n_blocks, device=dev)
        # Ghost positions within a padded block
        grids = torch.meshgrid(*[torch.arange(p, device=dev) for p in pad], indexing='ij')
        local = torch.stack([g.reshape(-1) for g in grids], dim=1)      # (vpad, nd)
        n_out = torch.zeros(local.shape[0], dtype=torch.int64, device=dev)
        for a in range(nd):
            n_out += ((local[:, a] < width) | (local[:, a] >= width + bshape[a])).long()
        outside = (n_out == 1) if faces_only else (n_out > 0)
        ghost = local[outside]                                          # (n_ghost, nd)
        ghost_pos = torch.nonzero(outside).reshape(-1)
        pstride = [int(np.prod(pad[a + 1:])) for a in range(nd)]
        src = torch.empty((n_blocks, ghost.shape[0]), dtype=torch.int64, device=dev)
        const_vals, const_count = [], 0
        chunk = max(1, (1 << 22) // max(1, ghost.shape[0]))
        for start in range(0, n_blocks, chunk):
            c = coords[start:start + chunk]
            gcell = []
            for a in range(nd):
                n = int(self._ndiv[a])
                g = c[:, 1 + a, None] * bshape[a] + ghost[None, :, a] - width
                if self._bc[a] == 'PERIODIC':
                    g = torch.remainder(g, n)
                else:
                    g = torch.where(g < 0, -1 - g, torch.where(g >= n, 2 * n - 1 - g, g))
                gcell.append(g)
            blk = [torch.div(gcell[a], bshape[a], rounding_mode='floor') for a in range(nd)]
            loc = [gcell[a] - blk[a] * bshape[a] for a in range(nd)]
            fpos = c[:, 0, None].expand_as(gcell[0])
            sb = lookup[(fpos,) + tuple(blk)]
            off = torch.zeros_like(sb)
            for a in range(nd):
                off += (loc[a] + width) * pstride[a]
            s = torch.where(sb >= 0, sb * vpad + off, torch.zeros_like(sb))
            inact = sb < 0
            if bool(inact.any()):
                fi = fpos[inact]
                field_idx = torch.as_tensor(np.asarray(fields), device=dev)[fi]
                vals = self._phi_d[(field_idx,) + tuple(gcell[a][inact] for a in range(nd))]
                s[inact] = n_blocks * vpad + const_count + torch.arange(vals.numel(), device=dev)
                const_vals.append(vals)
                const_count += vals.numel()
            src[start:start + chunk] = s
        const = torch.cat(const_vals) if const_vals else torch.zeros(0, dtype=self._phi_d.dtype, device=dev)
        return coords, ghost_pos, src, const

# =====================================================================================

    def _reinit_pde_blocks(self, fields: Sequence[int], band: float, bshape: List[int]) -> bool:
        """
        `_reinit_pde()` restricted to the active blocks of `fields`, written back in place.

        The fields are split into blocks of shape `bshape`. Only blocks within
        one block of a value inside the band are iterated, as one batch with two
        ghost layers per block, which are filled from the neighboring blocks
        after every iteration. Values elsewhere are the clamped values and do
        not change. Returns False, without changing anything, when more than a fifth of
        the blocks are active and the dense computation is faster.
        """
        nd = self._ndim
        active = self._get_active_blocks(fields, bshape, band)
        # Above about a fifth of the blocks, the dense iteration is faster (measured on a GPU
        # at 256^3: 3.7 s dense, 5.3 s with 32 percent active blocks, 2.4 s with 13 percent)
        if float(active.float().mean()) > self._block_max_fraction:
            return False
        coords, ghost_pos, src, const = self._get_block_halo_map(fields, active, bshape, 2)
        n_real = coords.shape[0]
        if n_real == 0:
            return True
        pad = [s + 4 for s in bshape]
        vpad = int(np.prod(pad))
        # The compiled update sees blocks in chunks of a fixed size, and fewer blocks are padded
        # to a power of two with inert blocks at +band, so that it is compiled for few shapes
        chunk = max(1, (1 << 24) // vpad)
        n_blocks = n_real
        if self._use_compile:
            n_blocks = 1 << int(np.ceil(np.log2(max(n_real, 64)))) if n_real <= chunk else -(-n_real // chunk) * chunk
        if n_blocks > n_real:
            const = torch.cat([const, const.new_full((1,), float(band))])
            cidx = n_real * vpad + const.numel() - 1
            src = torch.where(src >= n_real * vpad, src + (n_blocks - n_real) * vpad, src)
            cidx += (n_blocks - n_real) * vpad
            src = torch.cat([src, src.new_full((n_blocks - n_real, src.shape[1]), cidx)])
        if n_blocks * vpad + const.numel() < (1 << 31):
            src = src.to(torch.int32)                                    # halves the index traffic
        nb = [int(n) // s for n, s in zip(self._ndiv, bshape)]
        perm = list(range(0, 2 * nd, 2)) + list(range(1, 2 * nd, 2))
        split = []
        for a in range(nd):
            split += [nb[a], bshape[a]]

        def blocks_of(k):
            return self._phi_d[k].view(split).permute(*perm)          # (*nb, *bshape) view

        phi0 = torch.full([n_blocks] + list(bshape), float(band), dtype=self._phi_d.dtype, device=self._device)
        for i, k in enumerate(fields):
            sel = torch.nonzero(coords[:, 0] == i).reshape(-1)
            if sel.numel():
                phi0[sel] = blocks_of(k)[tuple(coords[sel, 1 + a] for a in range(nd))]
        storage = torch.empty(n_blocks * vpad + const.numel(), dtype=phi0.dtype, device=self._device)
        storage[n_blocks * vpad:] = const
        buf = storage[:n_blocks * vpad].view([n_blocks] + pad)
        flat = storage
        dst = (torch.arange(n_blocks, device=self._device, dtype=src.dtype)[:, None] * vpad
               + ghost_pos.to(src.dtype)[None, :]).reshape(-1)
        src = src.reshape(-1)
        fill_fn = _halo_fill
        if self._use_compile:
            global _COMPILED_HALO_FILL
            if _COMPILED_HALO_FILL is None:
                _COMPILED_HALO_FILL = torch.compile(_halo_fill, dynamic=True)
            fill_fn = _COMPILED_HALO_FILL

        def fill(b):
            fill_fn(flat, dst, src)

        out = self._reinit_pde(phi0, band, buf=buf, fill=fill, chunk=chunk)
        del storage, buf, src
        for i, k in enumerate(fields):
            sel = torch.nonzero(coords[:, 0] == i).reshape(-1)
            if sel.numel():
                blocks_of(k)[tuple(coords[sel, 1 + a] for a in range(nd))] = out[sel]
        return True

# =====================================================================================

    def _get_reinit_update(self, buf: torch.Tensor, lead: int, coef: torch.Tensor, sgn: torch.Tensor,
                           cross: list) -> torch.Tensor:
        """
        One pseudo time step update of `_reinit_pde()`, evaluated in place where possible.

        The one sided differences are evaluated everywhere as if no interface
        were crossed and then replaced at the crossing links, where the values
        are computed from the five point stencil gathered from the padded field.
        """
        nd = self._ndim
        bf = buf.reshape(-1) if buf.is_contiguous() else None
        acc = None
        for a in range(nd):
            h = float(self._ddiv[a])
            d = lead + a
            m = buf.shape[d] - 4
            c = self._padded_view(buf, lead, a, 2, m)
            lim = self._get_limited_second_differences(buf, lead, a)
            dp = self._padded_view(buf, lead, a, 3, m) - c
            dp.div_(h).sub_(lim.narrow(d, 1, m))
            dm = c - self._padded_view(buf, lead, a, 1, m)
            dm.div_(h).add_(lim.narrow(d, 0, m))
            del lim
            s = buf.stride(d)
            for (idx, q, t), dd, step in zip(cross[a], (dp, dm), (1, -1)):
                if idx.numel() == 0:
                    continue
                f0 = bf[q]
                f1, fm1 = bf[q + step * s], bf[q - step * s]
                f2 = bf[q + 2 * step * s]
                d2_0 = (f1 - 2.0 * f0) + fm1 if step > 0 else (fm1 - 2.0 * f0) + f1
                d2_n = (f2 - 2.0 * f1) + f0 if step > 0 else (f0 - 2.0 * f1) + f2
                c_lim = self._minmod(d2_0, d2_n)
                if step > 0:
                    dd.view(-1)[idx] = -f0 / (t * h) - t * c_lim / (2.0 * h)
                else:
                    dd.view(-1)[idx] = f0 / (t * h) + t * c_lim / (2.0 * h)
            # Godunov: max(relu(s dm), relu(-s dp))^2, the upwind branch for the sign s of phi0
            dm.mul_(sgn).clamp_(min=0.0)
            dp.mul_(sgn).neg_().clamp_(min=0.0)
            torch.maximum(dm, dp, out=dm)
            dm.square_()
            del dp
            acc = dm if acc is None else acc.add_(dm)
        return acc.sqrt_().sub_(1.0).mul_(coef)

# =====================================================================================

    def _get_compiled_reinit_update(self):
        """
        The compiled update of `_reinit_pde()`, or None if compilation is not available.
        """
        global _COMPILED_REINIT_STEP
        if _COMPILED_REINIT_STEP is None:
            try:
                _COMPILED_REINIT_STEP = _compile(_reinit_step)
            except Exception as err:                                  # pragma: no cover
                print(f"Warning: torch.compile is not available ({err}), using the uncompiled reinitialization")
                self._use_compile = False
                return None
        return _COMPILED_REINIT_STEP
# =====================================================================================

    def do_interaction_correction(self, method: Optional[str] = None, report: bool = False) -> Optional[Dict[str, float]]:
        """
        Remove voids and overlaps between adjacent mobile level sets.

        'MBO' applies `phi_i <- (phi_i - max_{j != i} phi_j)/2` at every point
        (Merriman, Bence and Osher 1994). 'Losasso' subtracts the mean of the two
        largest values from every field (Losasso et al. 2006), which gives the same
        zero contours. Both should be applied to signed distance functions, so a
        reinitialization should precede the correction, and both destroy the
        signed distance property, so another reinitialization should follow.

        The 'Lagrange' and 'Source' corrections are not projections but source
        terms in the evolution equation, applied by `do_step_update()`. 'Lagrange'
        adds `-mu lambda (sum_j H(phi_j) - 1)` with one global Lagrange multiplier
        (Zhao et al. 1996, Hallberg and Bulatov 2019), evaluated from the
        previous step. 'Source' adds `-w_i Lambda (sum_j H(phi_j) - 1)` with per
        domain weights (Li and Bernacki 2025, 2026), see
        `set_domain_source_weights()`. For these two methods this function only
        reports voids and overlaps.

        Immobile level sets are not changed and are not used as competitors. The
        condition where interfaces meet immobile surfaces is set by
        `contact_condition`.

        Parameters
        ----------
        method : str, optional
            'MBO', 'Losasso', 'Lagrange' or 'Source'. Defaults to the
            configuration value `correction_method`. The source term methods
            only take effect when set as `correction_method`.
        report : bool, optional
            If True, return the void and overlap fractions before and after the correction.

        Returns
        -------
        result : dict or None
            With `report=True`, the keys 'void_before', 'overlap_before',
            'void_after' and 'overlap_after' give fractions of grid points.
        """
        if self._phi_d is None:
            raise RuntimeError("No level set fields set, call set_phi() first")
        method = self._correction_method if method is None else str(method).upper()
        if method not in ('MBO', 'LOSASSO', 'LAGRANGE', 'SOURCE'):
            raise ValueError("correction method must be 'MBO', 'Losasso', 'Lagrange' or 'Source'")

        idx = np.flatnonzero(self._field_mobile)
        result = None
        if report:
            result = {}
            result['void_before'], result['overlap_before'] = self.get_void_overlap()
        if idx.size >= 2 and method in ('MBO', 'LOSASSO'):
            # Largest and second largest value and index of the largest, accumulated one field at a time
            v1 = torch.full_like(self._phi_d[0], -float('inf'))
            v2 = torch.full_like(self._phi_d[0], -float('inf'))
            i1 = torch.full(v1.shape, -1, dtype=torch.int32, device=self._device)
            for k in idx:
                v = self._phi_d[k]
                larger = v > v1
                v2 = torch.where(larger, v1, torch.maximum(v2, v))
                v1 = torch.where(larger, v, v1)
                i1 = torch.where(larger, torch.full_like(i1, int(k)), i1)
            for k in idx:
                if method == 'MBO':
                    other = torch.where(i1 == int(k), v2, v1)
                    self._phi_d[k].sub_(other).mul_(0.5)
                else:
                    self._phi_d[k].sub_(0.5 * (v1 + v2))
            self._apply_pinning()
        if report:
            result['void_after'], result['overlap_after'] = self.get_void_overlap()
        return result

# =====================================================================================

    def get_void_overlap(self) -> tuple:
        """
        Get the fractions of grid points in voids and in overlaps.

        A void point has no positive level set, an overlap point has more than
        one positive mobile level set. Points inside immobile domains are not
        counted as voids.

        Returns
        -------
        void_fraction : float
            Fraction of grid points in voids.
        overlap_fraction : float
            Fraction of grid points in overlaps.
        """
        n_pos = torch.zeros(self._phi_d.shape[1:], dtype=torch.int32, device=self._device)
        in_immobile = torch.zeros(self._phi_d.shape[1:], dtype=torch.bool, device=self._device)
        for k in range(self._phi_d.shape[0]):
            if self._field_mobile[k]:
                n_pos += (self._phi_d[k] > 0).to(torch.int32)
            else:
                in_immobile |= self._phi_d[k] > 0
        void = (n_pos == 0) & ~in_immobile
        n = float(np.prod(self._ndiv))
        return float(void.sum()) / n, float((n_pos >= 2).sum()) / n

# =====================================================================================

    def _label_components(self, values: np.ndarray) -> tuple:
        """
        Connected components of the regions of equal value in an integer map, joined
        across periodic boundaries. Points with negative values are background.

        Returns the component labels (0 for background) and the number of components.
        """
        from skimage import measure
        lab, n = measure.label(values, background=-1, connectivity=1, return_num=True)
        if n == 0:
            return lab, 0
        rows, cols = [], []
        for a in range(self._ndim):
            if self._bc[a] != 'PERIODIC':
                continue
            first, last = np.take(lab, 0, axis=a), np.take(lab, -1, axis=a)
            same = (first > 0) & (last > 0) & (np.take(values, 0, axis=a) == np.take(values, -1, axis=a))
            rows.append(first[same])
            cols.append(last[same])
        if rows and sum(r.size for r in rows):
            r, c = np.concatenate(rows), np.concatenate(cols)
            graph = sparse.coo_matrix((np.ones(r.size), (r, c)), shape=(n + 1, n + 1))
            n_cc, cc = sparse.csgraph.connected_components(graph, directed=False)
            # Renumber so that background stays 0 and components are 1 .. n
            uniq, relabel = np.unique(cc[1:], return_inverse=True)
            lut = np.concatenate([[0], relabel + 1])
            lab = lut[lab]
            n = uniq.size
        return lab, n

# =====================================================================================

    def get_domain_map(self) -> np.ndarray:
        """
        Get the domain ID at every grid point.

        Points inside an immobile domain get its ID. Other points get the ID of the
        domain with the largest positive mobile level set. Points where no level
        set is positive (voids) get -1.

        With coloring, the domains sharing a field are told apart by connected
        components, which are matched to the previous domain map by largest
        overlap. Small fragments that match no domain of their field, which can
        appear at junctions, are given the ID of the nearest domain of the same
        field. A warning is printed if a component overlaps two domains of its
        field, which indicates coalescence (see `do_recoloring()`).

        Returns
        -------
        domain_map : ndarray of int, shape ndiv
            Domain ID at each grid point, -1 in voids.
        """
        # Field with the largest value at every point, found on the device, -1 where no field is positive
        phi = self._phi_d
        vals, fidx = torch.max(phi, dim=0)
        positive = vals > 0
        imm = np.flatnonzero(~self._field_mobile)
        if imm.size:
            imm_d = torch.as_tensor(imm, device=self._device)
            vi, ii = torch.max(phi[imm_d], dim=0)
            fidx = torch.where(vi > 0, imm_d[ii], fidx)
            del vi, ii
        fmap = torch.where(positive, fidx, torch.full_like(fidx, -1)).to(torch.int32).cpu().numpy()
        del vals, fidx, positive
        n_fields = phi.shape[0]
        ids, dfield = self._domain_ids, self._domain_field
        n_per_field = np.bincount(dfield, minlength=n_fields)
        single = np.full(n_fields + 1, -1, dtype=np.int64)       # last entry for fmap = -1
        alone = n_per_field[dfield] == 1
        single[dfield[alone]] = ids[alone]
        domain_map = single[fmap]
        multi = (fmap >= 0) & (n_per_field[np.clip(fmap, 0, None)] >= 2)
        if not multi.any():
            self._domain_map_prev = domain_map
            return domain_map

        # Fields holding several domains: components of each field, matched to the previous map
        lab, n = self._label_components(np.where(multi, fmap, -1))
        sel = lab > 0
        comp = lab[sel]
        comp_field = np.full(n + 1, -1, dtype=np.int64)
        comp_field[comp] = fmap[sel]
        comp_to_id = np.full(n + 1, -1, dtype=np.int64)
        prev = self._domain_map_prev if self._domain_map_prev is not None else self._domain_map0
        if prev is not None:
            p = prev[sel]
            known = np.isin(p, ids)
            pos = np.searchsorted(ids, np.where(known, p, ids[0]))
            ok = known & (dfield[pos] == comp_field[comp])
            if ok.any():
                n_ids = ids.size
                key = comp[ok].astype(np.int64) * n_ids + pos[ok]
                if (n + 1) * n_ids <= 50_000_000:
                    counts = np.bincount(key, minlength=(n + 1) * n_ids).reshape(n + 1, n_ids)
                    best = np.argmax(counts, axis=1)
                    rows = np.arange(n + 1)
                    has = counts[rows, best] > 0
                    comp_to_id[has] = ids[best[has]]
                    # Coalescence check, a second domain covering a sizable part of a component
                    size = np.bincount(comp, minlength=n + 1)
                    big = (counts > 0.2 * size[:, None]) & (counts > 4)
                    big[rows, best] = False
                    for c, j in zip(*np.nonzero(big)):
                        print(f"Warning: domains {comp_to_id[c]} and {ids[j]} in field {comp_field[c]} may have coalesced, call do_recoloring() more often")
                else:
                    keys, counts = np.unique(key, return_counts=True)
                    c_of, j_of = keys // n_ids, keys % n_ids
                    order = np.lexsort((-counts, c_of))
                    c_of, j_of, counts = c_of[order], j_of[order], counts[order]
                    first = np.concatenate([[True], c_of[1:] != c_of[:-1]])
                    comp_to_id[c_of[first]] = ids[j_of[first]]
                    size = np.bincount(comp, minlength=n + 1)
                    for c, j, cnt in zip(c_of[~first], j_of[~first], counts[~first]):
                        if cnt > 0.2 * size[c] and cnt > 4:
                            print(f"Warning: domains {comp_to_id[c]} and {ids[j]} in field {comp_field[c]} may have coalesced, call do_recoloring() more often")
        domain_map[sel] = comp_to_id[comp]

        # Fragments without a match get the ID of the nearest matched domain of the field
        unmatched = sel & (domain_map == -1)
        if unmatched.any():
            for k in np.unique(fmap[unmatched]):
                region = fmap == k
                matched = region & (domain_map >= 0)
                if not matched.any():
                    continue
                um = unmatched & region
                _, inds = ndi.distance_transform_edt(~matched, return_indices=True)
                domain_map[um] = domain_map[tuple(inds)][um]
        self._domain_map_prev = domain_map
        return domain_map

# =====================================================================================

    def _get_domain_extents(self, domain_map: np.ndarray) -> Dict[int, list]:
        """
        Extent of every domain along every axis.

        Returns a dictionary from domain ID to a list with the first index and
        the length of the domain's extent along each axis. On a periodic axis
        the shorter of the extents seen from the grid and from the grid
        shifted by half its length is used, so a domain that crosses the
        boundary gets a short extent that wraps around.
        """
        nd = self._ndim
        lab = torch.as_tensor(np.asarray(domain_map), device=self._device).reshape(-1).to(torch.int64) + 1
        size = int(lab.max()) + 1                  # background -1 becomes 0
        present = torch.bincount(lab, minlength=size) > 0
        present[0] = False
        ids = torch.nonzero(present).reshape(-1)
        starts, lengths = [], []
        for a in range(nd):
            n = int(domain_map.shape[a])
            view = [1] * nd
            view[a] = n
            coord = torch.arange(n, device=self._device).reshape(view).expand(domain_map.shape).reshape(-1)

            def extent(c):
                lo = torch.full((size,), n, dtype=torch.int64, device=self._device).scatter_reduce_(0, lab, c, 'amin')
                hi = torch.full((size,), -1, dtype=torch.int64, device=self._device).scatter_reduce_(0, lab, c, 'amax')
                return lo[ids], (hi - lo + 1)[ids]

            lo, length = extent(coord)
            if self._bc[a] == 'PERIODIC':
                shift = n // 2
                lo2, length2 = extent((coord + shift) % n)
                shorter = length2 < length
                lo = torch.where(shorter, (lo2 - shift) % n, lo)
                length = torch.where(shorter, length2, length)
            del coord
            starts.append(lo.cpu().numpy())
            lengths.append(length.cpu().numpy())
        extents = {int(i) - 1: [(int(starts[a][k]), int(lengths[a][k])) for a in range(nd)]
                   for k, i in enumerate(ids.cpu().numpy())}
        return extents

    def _get_domain_window(self, extent: list, margin: int) -> tuple:
        """
        Index window around a domain, `margin` cells beyond its extent along every axis.

        `extent` holds per axis the first index and the length of the domain's
        extent (see `_get_domain_extents`). Returns per axis the grid indices of
        the window (wrapped on periodic axes) and the slice of the window that
        maps one to one onto the grid. On a periodic axis that the window would
        cover entirely, the window holds the whole axis plus `margin` wrapped
        cells on each side.
        """
        idx, keep = [], []
        for a in range(self._ndim):
            n = int(self._ndiv[a])
            lo, length = int(extent[a][0]), int(extent[a][1])
            if self._bc[a] == 'PERIODIC':
                if length + 2 * margin >= n:
                    idx.append(np.arange(-margin, n + margin) % n)
                    keep.append(slice(margin, margin + n))
                else:
                    idx.append(np.arange(lo - margin, lo + length + margin) % n)
                    keep.append(slice(None))
            else:
                idx.append(np.arange(max(lo - margin, 0), min(lo + length - 1 + margin, n - 1) + 1))
                keep.append(slice(None))
        return idx, keep

# =====================================================================================

    def _append_field(self, value: float) -> None:
        """
        Add one mobile level set field with the constant `value`.

        The fields are held in one tensor, so a new field means a new tensor.
        On a GPU without room for the old and the new tensor at the same time,
        the old fields are first moved to host memory, which keeps the device
        memory at the size of the new tensor.
        """
        n, shape = self._phi_d.shape[0], self._phi_d.shape[1:]
        need = (n + 1) * self._phi_d[0].numel() * self._phi_d.element_size()
        via_host = False
        if self._device.type == 'cuda':
            free = torch.cuda.mem_get_info(self._device)[0]
            free += torch.cuda.memory_reserved(self._device) - torch.cuda.memory_allocated(self._device)
            via_host = need > 0.8 * free
        old = self._phi_d.cpu() if via_host else self._phi_d
        self._phi_d = None
        phi = torch.empty((n + 1, *shape), dtype=old.dtype, device=self._device)
        phi[:n].copy_(old)
        phi[n].fill_(value)
        del old
        self._phi_d = phi
        self._field_mobile = np.append(self._field_mobile, True)

# =====================================================================================

    def _move_domain(self, domain_index: int, new_field: int, domain_map: np.ndarray, band: float,
                     extent: Optional[list] = None) -> None:
        """
        Move one domain from its current field to another field.

        In the new field, the domain gets the values of the old field at points
        that are closer to it than to any other domain of the old field. Elsewhere
        within `band` of the domain, the signed distance from its pixel or voxel
        mask is used. The new field takes the maximum of its own values and these.
        In the old field, the points closer to the moved domain get the signed
        distance from the masks of the remaining domains of that field. Both
        fields should be reinitialized afterwards.

        Only a window around the domain is processed. It reaches twice the
        distance of interest beyond the domain, so that the distances to the
        other domains of the field are exact wherever they are used. The
        extent of the domain (see `_get_domain_extents`) is computed from the
        map if it is not given.
        """
        d_id = self._domain_ids[domain_index]
        old_field = int(self._domain_field[domain_index])
        if extent is None:
            extent = self._get_domain_extents(np.where(domain_map == d_id, d_id, -1))[int(d_id)]
        h = float(np.max(self._ddiv))
        half = 0.5 * float(np.min(self._ddiv))
        reach = band + 2.0 * h
        margin = int(np.ceil(2.0 * reach / float(np.min(self._ddiv))))
        idx, keep = self._get_domain_window(extent, margin)
        window = np.ix_(*idx)
        sub_map = domain_map[window]
        sub_mask = sub_map == d_id
        others_ids = self._domain_ids[(self._domain_field == old_field) & (self._domain_ids != d_id)]
        sub_others = np.isin(sub_map, others_ids)
        dist = ndi.distance_transform_edt(~sub_mask, sampling=self._ddiv)
        region = dist <= band + h
        if sub_others.any():
            dist_others = ndi.distance_transform_edt(~sub_others, sampling=self._ddiv)
        else:
            dist_others = np.full(sub_mask.shape, np.inf)
        closer = region & (dist < dist_others)
        # Keep the part of the window that maps one to one onto the grid
        kp = tuple(keep)
        dist, dist_others, region, closer = dist[kp], dist_others[kp], region[kp], closer[kp]
        grid_idx = [i[k] for i, k in zip(idx, keep)]
        if new_field >= self._phi_d.shape[0]:
            self._append_field(-band)
        self._pinned_values = None
        self._junction_weights = None
        self._invalidate_stored_maps()
        nd = self._ndim
        I = tuple(torch.as_tensor(g, device=self._device).reshape([-1 if b == a else 1 for b in range(nd)])
                  for a, g in enumerate(grid_idx))
        old_vals = self._phi_d[old_field][I]
        new_vals = self._phi_d[new_field][I]
        closer_d = torch.as_tensor(closer, device=self._device)
        region_d = torch.as_tensor(region, device=self._device)
        fallback = self.to_device(np.clip(-(dist - half), -band, band))
        values = torch.where(closer_d, old_vals, fallback)
        self._phi_d[new_field][I] = torch.where(region_d, torch.maximum(new_vals, values), new_vals)
        old_fill = self.to_device(np.clip(-(dist_others - half), -band, band))
        self._phi_d[old_field][I] = torch.where(closer_d, old_fill, old_vals)
        self._domain_field[domain_index] = new_field

# =====================================================================================

    def do_recoloring(self, separation: Optional[int] = None, reinitialize: bool = True) -> int:
        """
        Reassign domains to level set fields to prevent coalescence.

        With coloring, several domains share a level set field. During the
        evolution, topological changes can bring two domains of the same field
        close to each other, and they would merge if they came into contact.
        This function finds pairs of mobile domains in the same field whose
        distance in the current adjacency graph is at most `separation`
        (counted as in `do_coloring()`), and
        moves the smaller domain of each pair to a field where it has no
        conflicts, or to a new field (Krill and Chen 2002, Scholtes et al. 2015).
        The affected fields are reinitialized.

        Call it at regular intervals, for example together with
        `do_reinitialization()`. With `separation >= 2`, a conflict is detected
        while the two domains are still separated by at least one other domain.

        Parameters
        ----------
        separation : int, optional
            Graph distance at or below which two domains may not share a field.
            Defaults to the configuration value `coloring_separation`. Domains
            touching at a corner count as neighbors.
        reinitialize : bool, optional
            Reinitialize the affected fields after moving domains (default True).

        Returns
        -------
        n_moved : int
            Number of domains moved to another field.
        """
        if self._phi_d is None:
            raise RuntimeError("No level set fields set, call set_phi() first")
        if separation is None:
            separation = self._coloring_separation
        separation = max(int(separation), 1)
        if np.unique(self._domain_field).size == self._domain_field.size:
            return 0  # one domain per field, nothing to do
        if self._verbose:
            tstart = time.time()

        domain_map = self.get_domain_map()
        counts = np.bincount(domain_map.ravel() + 1)[1:]
        present_ids = np.flatnonzero(counts)
        volumes = counts[present_ids]
        index_of = {int(d): i for i, d in enumerate(self._domain_ids)}
        vol = {int(d): int(v) for d, v in zip(present_ids, volumes)}

        # Conflict graph of the present domains
        n = present_ids.size
        if n == 0:
            return 0
        immobile = ~self._domain_mobile[np.searchsorted(self._domain_ids, present_ids)]
        conflict = self._get_conflict_graph(domain_map, present_ids, immobile, separation)
        def field_of(i):
            return int(self._domain_field[index_of[int(present_ids[i])]])

        def mobile(i):
            return bool(self._domain_mobile[index_of[int(present_ids[i])]])

        band = self._get_band_distance()
        if band is None:
            band = 6.0 * float(np.max(self._ddiv))
        extents = self._get_domain_extents(domain_map)
        moved = 0
        changed_fields = set()
        for i in range(n):
            for j in conflict.rows[i]:
                if j <= i or not (mobile(i) and mobile(j)) or field_of(i) != field_of(j):
                    continue
                # Move the smaller of the two domains
                m = i if vol[int(present_ids[i])] <= vol[int(present_ids[j])] else j
                busy = {field_of(q) for q in conflict.rows[m]}
                mobile_fields = [k for k in np.flatnonzero(self._field_mobile) if k != field_of(m)]
                target = next((int(k) for k in mobile_fields if k not in busy), self._phi_d.shape[0])
                changed_fields.update([field_of(m), target])
                self._move_domain(index_of[int(present_ids[m])], target, domain_map, band,
                                  extent=extents[int(present_ids[m])])
                moved += 1
        if moved and reinitialize:
            self.do_reinitialization(fields=sorted(changed_fields))
        if self._verbose:
            print(f'Recoloring moved {moved} domains in {time.time() - tstart:.3f} s, {self._phi_d.shape[0]} fields in use')
        return moved

# =====================================================================================

    def add_domain(self, coordinates: Union[Sequence[float], np.ndarray], radius: float,
                   orientations: Optional[np.ndarray] = None, reinitialize: bool = True) -> np.ndarray:
        """
        Add new mobile domains, such as nuclei, as discs (2D) or spheres (3D).

        Each new domain gets the exact signed distance to its disc or sphere,
        honoring periodic boundaries, and is cut out of the mobile domains it
        overlaps. With coloring, a new domain is placed in an existing field
        that has no domain within `band_width` plus two grid spacings of it, or
        in a new field if there is none, so the number of fields grows only when
        needed. Domains added in one call are placed one after the other, so
        they can share a field when they lie far enough apart. Without coloring,
        every new domain gets a new field. The new domains get the IDs
        following the largest existing ID, are mobile and have zero stored
        energy unless `set_stored_energy()` gives them another value. Call
        `do_property_update()` afterwards when interface properties or stored
        energies depend on the domains.

        The function can be called at any time during a run, for example to add
        nuclei at a given rate. Disc or sphere radii should be at least a few
        grid spacings, since smaller domains are not resolved by the grid.

        Parameters
        ----------
        coordinates : array_like, shape (n, ndim) or (ndim,)
            Centers of the new domains. The number of rows is the number of
            domains and the number of columns must equal the grid dimension.
        radius : float
            Radius of the discs or spheres.
        orientations : ndarray, optional
            Orientations of the new domains, required when orientations have been
            set by `set_domain_orientations()`. Shape (n,) of angles in 2D and
            (n, 3, 3) of orientation matrices in 3D, in the convention used there.
        reinitialize : bool, optional
            Reinitialize the fields that were changed (default True).

        Returns
        -------
        new_ids : ndarray of int, shape (n,)
            IDs of the new domains, in the order of `coordinates`.

        Raises
        ------
        ValueError
            If the coordinates do not match the grid dimension or lie outside the
            grid, if the radius is not positive, if two new domains overlap, if a
            new domain overlaps an immobile domain, or if orientations are missing
            or of the wrong shape.
        """
        if self._phi_d is None:
            raise RuntimeError("No level set fields set, call set_phi() first")
        centers = np.atleast_2d(np.asarray(coordinates, dtype=float))
        if centers.ndim != 2 or centers.shape[1] != self._ndim:
            raise ValueError(f"coordinates must have shape (n, {self._ndim}) for a {self._ndim}D grid, got {np.shape(coordinates)}")
        radius = float(radius)
        if not radius > 0.0:
            raise ValueError(f"radius must be positive, got {radius}")
        n_new = centers.shape[0]
        size = np.asarray(self._domain_size, dtype=float)
        outside = np.flatnonzero(np.any((centers < 0.0) | (centers > size), axis=1))
        if outside.size:
            raise ValueError(f"Centers {outside.tolist()} lie outside the grid")
        periodic = np.asarray(self.get_periodic())
        # Overlap among the new domains, with minimum image distances along periodic axes
        if n_new > 1:
            diff = centers[:, None, :] - centers[None, :, :]
            diff = np.where(periodic, diff - size * np.round(diff / size), diff)
            dist = np.sqrt(np.sum(diff ** 2, axis=2))
            i, j = np.nonzero(np.triu(dist < 2.0 * radius, k=1))
            if i.size:
                raise ValueError(f"New domains overlap, pairs {list(zip(i.tolist(), j.tolist()))[:10]}")
        if self._domain_orientations is not None:
            if orientations is None:
                raise ValueError("Orientations have been set, so orientations of the new domains are required")
            orientations = np.asarray(orientations, dtype=float)
            if orientations.shape[0] != n_new or orientations.shape[1:] != self._domain_orientations.shape[1:]:
                raise ValueError(f"orientations must have shape ({n_new}, {', '.join(str(s) for s in self._domain_orientations.shape[1:])})")
        band = self._get_band_distance()
        if band is None:
            band = 6.0 * float(np.max(self._ddiv))
        h = float(np.max(self._ddiv))
        gap = band + 2.0 * h
        reach = radius + max(gap, band)
        # The previous domain map is needed to label the new domains in shared fields
        if self._domain_map_prev is None:
            self.get_domain_map()
        prev = self._domain_map_prev.copy()

        def window(c):
            """Grid indices and distances to c of the points within reach, one array per axis."""
            idx, offs = [], []
            for a in range(self._ndim):
                d = float(self._ddiv[a])
                n = int(self._ndiv[a])
                lo, hi = int(np.floor((c[a] - reach) / d - 0.5)), int(np.ceil((c[a] + reach) / d - 0.5))
                i = np.arange(lo, hi + 1)
                x = (i + 0.5) * d - c[a]
                if periodic[a]:
                    i = np.mod(i, n)
                    if hi - lo + 1 > n:  # the window wraps onto itself, keep each index once
                        x = x - n * d * np.round(x / (n * d))
                        i, first = np.unique(i, return_index=True)
                        x = x[first]
                else:
                    keep = (i >= 0) & (i < n)
                    i, x = i[keep], x[keep]
                idx.append(i)
                offs.append(x)
            grids = np.meshgrid(*offs, indexing='ij')
            return idx, np.sqrt(sum(g ** 2 for g in grids))

        imm_fields = np.flatnonzero(~self._field_mobile)
        new_ids = int(self._domain_ids.max()) + 1 + np.arange(n_new)
        windows = []
        for c in centers:
            idx, dist = window(c)
            I = tuple(torch.as_tensor(g, device=self._device).reshape([-1 if b == a else 1 for b in range(self._ndim)])
                      for a, g in enumerate(idx))
            if imm_fields.size:
                inside = torch.as_tensor(dist <= radius, device=self._device)
                vals = self._phi_d[torch.as_tensor(imm_fields, device=self._device)][(slice(None),) + I]
                if bool(((vals > 0) & inside).any()):
                    raise ValueError(f"The new domain at {c.tolist()} overlaps an immobile domain")
            windows.append((idx, I, dist))

        changed = set()
        new_fields = np.empty(n_new, dtype=np.int64)
        for m, (idx, I, dist) in enumerate(windows):
            dist_d = self.to_device(dist)
            nucleus = torch.clamp(radius - dist_d, -band, band)
            # A field is free if none of its domains lies within the gap of the new domain
            near = dist_d <= radius + gap
            target = None
            for k in (np.flatnonzero(self._field_mobile) if self._use_coloring else []):
                if not bool((self._phi_d[int(k)][I][near] > 0).any()):
                    target = int(k)
                    break
            if target is None:
                target = self._phi_d.shape[0]
                self._append_field(-band)
            # Cut the new domain out of the mobile fields it overlaps
            inside = dist_d < radius + band
            for k in np.flatnonzero(self._field_mobile):
                k = int(k)
                if k == target:
                    continue
                vals = self._phi_d[k][I]
                if bool((vals[inside] > -band).any()):
                    self._phi_d[k][I] = torch.minimum(vals, -nucleus)
                    changed.add(k)
            self._phi_d[target][I] = torch.maximum(self._phi_d[target][I], nucleus)
            changed.add(target)
            new_fields[m] = target
            prev[np.ix_(*idx)] = np.where(dist <= radius, new_ids[m], prev[np.ix_(*idx)])

        # Register the new domains and drop the caches that depend on the domain set
        self._domain_ids = np.concatenate([self._domain_ids, new_ids])
        self._domain_field = np.concatenate([self._domain_field, new_fields])
        self._domain_mobile = np.concatenate([self._domain_mobile, np.ones(n_new, dtype=bool)])
        self._update_field_mobile()
        if self._domain_orientations is not None:
            self._domain_orientations = np.concatenate([self._domain_orientations, orientations])
            self._domain_orientations_d = None
        if self._source_weights is not None:
            self._source_weights = np.concatenate([self._source_weights, np.ones(n_new)])
            self._source_weight_maps = None
        self._domain_map_prev = prev
        self._junction_weights = None
        self._pinned_values = None
        self._invalidate_stored_maps()
        if reinitialize and changed:
            self.do_reinitialization(fields=sorted(changed))
        return new_ids

# =====================================================================================

    def add_scalar_field(self, name: str, value: Any = 0.0, capacity: Any = 1.0, conductivity: Any = 1.0,
                         source: Any = 0.0, time_scheme: str = 'Implicit', tolerance: float = 1.0e-8,
                         max_iterations: int = 2000, preconditioner: str = 'Multigrid') -> setup_field:
        """
        Add a scalar field, such as temperature or concentration, on the grid.

        The field follows `c du/dt = div(k grad u) + Q` (see `pylset_field.setup_field`)
        and starts at the current time. Advance it with `do_field_update()`.
        Boundary conditions are set on the returned field with `set_bc()`. Faces of
        axes that are periodic for the level sets are periodic, the others are
        insulated ('Neumann' with zero flux) until set otherwise.

        Parameters
        ----------
        name : str
            Name of the field, used by `get_scalar_field()`.
        value : float, ndarray or callable, optional
            Initial value, a number, an array of shape `ndiv` or a function of the
            cell center coordinates.
        capacity : float, ndarray or callable, optional
            Capacity c, a number, an array or a function of the field `f(u)`.
        conductivity : float, ndarray or callable, optional
            Conductivity k, given like the capacity.
        source : float, ndarray or callable, optional
            Volumetric source Q, a number, an array or a function `f(x, y, t)` or
            `f(x, y, z, t)` of the coordinates and the time.
        time_scheme : str, optional
            'Implicit' (default), 'Crank-Nicolson', 'Explicit' or 'Steady'.
        tolerance : float, optional
            Relative residual of the conjugate gradient iterations.
        max_iterations : int, optional
            Largest number of conjugate gradient iterations per update.
        preconditioner : str, optional
            'Multigrid' (default) or 'Jacobi'.

        Returns
        -------
        field : setup_field
            The new field.

        Raises
        ------
        ValueError
            If a field of the same name exists.
        """
        if name in self._scalar_fields:
            raise ValueError(f"A scalar field named {name!r} exists already")
        field = setup_field(self, name, value=value, capacity=capacity, conductivity=conductivity, source=source,
                            time_scheme=time_scheme, tolerance=tolerance, max_iterations=max_iterations,
                            preconditioner=preconditioner)
        self._scalar_fields[name] = field
        return field

# =====================================================================================

    def get_scalar_field(self, name: str) -> setup_field:
        """
        Get a scalar field by name.

        Parameters
        ----------
        name : str
            Name given in `add_scalar_field()`.

        Returns
        -------
        field : setup_field
            The field.
        """
        if name not in self._scalar_fields:
            raise KeyError(f"No scalar field named {name!r}, the fields are {list(self._scalar_fields)}")
        return self._scalar_fields[name]

# =====================================================================================

    def do_field_update(self) -> None:
        """
        Advance all scalar fields to the current time of the level sets.

        Each field is advanced by one step from its own time to the time of the
        simulation, so the fields can be updated every step or every few steps.
        With the default implicit scheme a step of any length is stable. A
        'Steady' field is also solved at the first call, before the time has
        advanced. The field factors of `set_field_dependence()` are then applied.
        """
        for field in self._scalar_fields.values():
            dt = self._time - field.get_time()
            if dt > 0.0 or (field.get_time_scheme() == 'Steady' and not field._solved):
                field.do_update(max(dt, 0.0))
        self._apply_field_factors()

# =====================================================================================

    def get_domain_volumes(self) -> Dict[int, float]:
        """
        Get the volume (area in 2D) of every domain present in the domain map.

        Returns
        -------
        volumes : dict
            Maps domain ID to volume.
        """
        dm = self.get_domain_map()
        cell = float(np.prod(self._ddiv))
        ids, counts = np.unique(dm[dm >= 0], return_counts=True)
        return {int(i): float(c) * cell for i, c in zip(ids, counts)}

# =====================================================================================

    def cleanup(self) -> None:
        """
        Release the level set fields and free GPU memory.
        """
        self._phi_d = None
        self._scalar_fields = {}
        self._field_dependence = None
        self._property_base = {}
        self._mirror_index_cache = {}
        if self._device.type == 'cuda':
            torch.cuda.empty_cache()
