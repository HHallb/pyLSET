# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import numpy as np
import torch
import time
import os
from scipy import ndimage as ndi
from scipy import sparse
from typing import Union, List, Optional, Dict, Any, Sequence, Callable
from pylset_io import setup_io

__version__ = '0.0.1'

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
        'curvature_form':        'full',
        'update_scheme':         'rk2',
        'sdf_method':            'EDT',
        'reinit_method':         'PDE',
        'reinit_iterations':     None,
        'band_width':            6.0,
        'correction_method':     'MBO',
        'use_coloring':          False,
        'coloring_separation':   2,
        'field_batch_size':      8,
        'contact_condition':     'neumann',
        'anisotropy_form':       'heterogeneous',
        'property_smoothing':    2,
        'source_strength':       1.0,
        'junction_weighting':    True,
        'junction_width':        None,
        'stored_energy':         None,
        'device_type':           'gpu',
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
        >>> sim = setup_simulation([64.0, 64.0], [128, 128], device_type='cpu')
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
        self.set_field_batch_size(cfg['field_batch_size'])
        self.set_contact_condition(cfg['contact_condition'])
        self.set_correction_method(cfg['correction_method'])
        self._mobility_fn         = None # Callable giving the mobility of an interface
        self._energy_fn           = None # Callable giving the energy of an interface
        self._stiffness_d         = None # Interface stiffness field (2D, 'stiffness' form)
        self._energy_grad_d       = None # Gradient of the energy field ('gradient' form)
        self._properties_valid    = True
        self._domain_orientations = None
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

        # State variables
        # ===============
        self._phi_d          = None # Level set fields, shape (n_fields, *ndiv)
        self._field_mobile   = None # True for fields that are evolved
        self._time           = 0.0
        self._step           = 0
        self._domain_map_prev = None
        self._contact_cache   = None # Mask and normal of immobile regions, built on demand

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
        """
        return self._dtime if self._dtime is not None else self.get_stable_dtime()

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

    def set_interface_mobility(self, interface_mobility: Union[float, np.ndarray, Callable]) -> None:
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
            mobility field is evaluated by `do_property_update()`.
        """
        if callable(interface_mobility):
            self._mobility_fn = interface_mobility
            self._interface_mobility = 1.0
            self._properties_valid = False
        else:
            self._mobility_fn = None
            self._interface_mobility = self._set_property(interface_mobility, 'interface_mobility')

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

    def set_interface_energy(self, interface_energy: Union[float, np.ndarray, Callable]) -> None:
        """
        Set the interface energy.

        Parameters
        ----------
        interface_energy : float, ndarray of shape ndiv or callable
            A constant energy, a field of local values, or a function
            `f(domain_a, domain_b, normal)` as described in
            `set_interface_mobility()`. A dependence on `normal` gives an
            inclination dependent energy.
        """
        self._energy_grad_d = None
        self._stiffness_d = None
        if callable(interface_energy):
            self._energy_fn = interface_energy
            self._interface_energy = 1.0
            self._properties_valid = False
        else:
            self._energy_fn = None
            self._interface_energy = self._set_property(interface_energy, 'interface_energy')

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
        grows, becomes `mu (gamma kappa + E_b - E_a)`, where kappa is the
        curvature with the sign that makes a convex domain shrink. Stored energy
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

    def _get_stored_energy_maps(self, nb: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        Grid maps for the stored energy driving force.

        At interface points the energy difference `D = E_b - E_a` between the
        domain across the interface (b) and the domain at the point (a) is
        evaluated, together with the field of b. Both are extended to the grid
        by nearest interface point. The field that owns a point then moves with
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
        dm = self.get_domain_map()
        idx, a, b = nb['index'], nb['domain_a'], nb['domain_b']
        inds = self._get_nearest_index(idx)
        mobile_b = self._field_mobile[np.clip(field_of[b], 0, None)] & (field_of[b] >= 0)
        d_pts = np.where(mobile_b, lut[b] - lut[a], 0.0)
        d_grid = d_pts[inds]
        f_nb = field_of[b][inds]
        e_map = np.where(dm >= 0, lut[dm], lut[a][inds])
        f_own = field_of[dm]
        immobile = (f_own >= 0) & ~self._field_mobile[np.clip(f_own, 0, None)]
        e_field = np.full(self._field_mobile.size, np.nan)
        for k in range(e_field.size):
            members = ids[self._domain_field == k]
            if members.size == 1:
                e_field[k] = lut[members[0]]
        mg = self._interface_mobility
        mob_max = float(torch.max(mg)) if isinstance(mg, torch.Tensor) else float(mg)
        vmax = mob_max * float(np.max(np.abs(d_pts))) if idx.size else 0.0
        return {'D': self.to_device(d_grid), 'e_map': self.to_device(e_map),
                'f_own': torch.as_tensor(f_own, device=self._device),
                'f_nb': torch.as_tensor(f_nb, device=self._device),
                'immobile': torch.as_tensor(immobile, device=self._device),
                'e_field': e_field, 'vmax': vmax}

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
            'heterogeneous' multiplies the curvature term by the local product of
            mobility and energy. 'gradient' adds the term `-mu grad(gamma).grad(phi)`
            (the 'HetGrad' form of Fausty et al. 2018), which acts where the
            energy varies, that is near junctions. Neither reproduces the
            junction angles of unequal energies on its own, use the 'Source'
            correction with junction weights for that (see
            `get_junction_weights()`). 'stiffness' (2D only) replaces the energy
            by the interface stiffness `gamma + d2gamma/dtheta2`, where theta is
            the inclination angle, which accounts for the torque from
            inclination dependent energies (Herring 1951).
        """
        af = str(anisotropy_form).lower()
        if af not in ('heterogeneous', 'gradient', 'stiffness'):
            raise ValueError("anisotropy_form must be 'heterogeneous', 'gradient' or 'stiffness'")
        if af == 'stiffness' and self._ndim != 2:
            raise ValueError("The 'stiffness' form is only available in 2D so far")
        self._anisotropy_form = af
        self._properties_valid = False if (getattr(self, '_energy_fn', None) is not None) else getattr(self, '_properties_valid', True)

# =====================================================================================

    def set_domain_orientations(self, orientations: Union[np.ndarray, Dict[int, Any]]) -> None:
        """
        Set the crystal orientation of every domain.

        Parameters
        ----------
        orientations : ndarray or dict
            An array in the order of `get_domain_ids()`, with angles (radians) in
            2D or rotation matrices of shape (3, 3) in 3D, or a dict mapping
            domain ID to orientation.
        """
        if isinstance(orientations, dict):
            orientations = np.array([orientations[int(d)] for d in self._domain_ids], dtype=float)
        orientations = np.asarray(orientations, dtype=float)
        if orientations.shape[0] != self._domain_ids.size:
            raise ValueError(f"Expected {self._domain_ids.size} orientations, got {orientations.shape[0]}")
        self._domain_orientations = orientations
        self._properties_valid = False

# =====================================================================================

    def get_domain_orientations(self, domain_ids: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Get domain orientations.

        Parameters
        ----------
        domain_ids : ndarray of int, optional
            Domains to look up. Defaults to all domains.

        Returns
        -------
        orientations : ndarray
            Orientations in the order of `domain_ids`.
        """
        if self._domain_orientations is None:
            raise RuntimeError("No orientations set, call set_domain_orientations() first")
        if domain_ids is None:
            return self._domain_orientations
        idx = np.searchsorted(self._domain_ids, np.asarray(domain_ids))
        return self._domain_orientations[idx]

# =====================================================================================

    def _set_property(self, value: Union[float, np.ndarray], name: str) -> Union[float, torch.Tensor]:
        """
        Validate a scalar or field property and move fields to the device.
        """
        if np.isscalar(value):
            if value <= 0:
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
        if self._anisotropy_form == 'stiffness' and self._stiffness_d is not None:
            return self._interface_mobility * self._stiffness_d
        return self._interface_mobility * self._interface_energy

# =====================================================================================

    def set_curvature_form(self, curvature_form: str) -> None:
        """
        Set the discretization of the curvature term.

        Parameters
        ----------
        curvature_form : str
            'laplacian' uses `mu gamma lap(phi)`, valid while `phi` is a signed
            distance function (Bernacki et al. 2011). 'full' uses
            `mu gamma |grad phi| div(grad phi/|grad phi|)`.
        """
        cf = str(curvature_form).lower()
        if cf not in ('laplacian', 'full'):
            raise ValueError("curvature_form must be 'laplacian' or 'full'")
        self._curvature_form = cf

# =====================================================================================

    def set_update_scheme(self, update_scheme: str) -> None:
        """
        Set the explicit time integration scheme.

        Parameters
        ----------
        update_scheme : str
            'euler' (forward Euler), 'rk2' or 'rk3' (strong stability preserving
            Runge–Kutta schemes of Shu and Osher 1988).
        """
        us = str(update_scheme).lower()
        if us not in ('euler', 'rk2', 'rk3'):
            raise ValueError("update_scheme must be 'euler', 'rk2' or 'rk3'")
        self._update_scheme = us

# =====================================================================================

    def get_update_scheme(self) -> str:
        """
        Get the time integration scheme.

        Returns
        -------
        update_scheme : str
            'euler', 'rk2' or 'rk3'.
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

    def set_field_batch_size(self, field_batch_size: Optional[int]) -> None:
        """
        Set the number of level set fields processed together.

        `do_step_update()` evaluates the right hand side for this many fields at
        a time, which limits the temporary memory to a multiple of the batch
        size rather than of the total number of fields. Smaller batches use less
        memory, larger batches run faster on GPUs with enough memory.

        Parameters
        ----------
        field_batch_size : int or None
            Number of fields per batch. None processes all fields at once.

        Raises
        ------
        ValueError
            If the batch size is not positive.
        """
        if field_batch_size is not None and int(field_batch_size) < 1:
            raise ValueError(f"field_batch_size must be a positive integer or None, got {field_batch_size}")
        self._field_batch_size = None if field_batch_size is None else int(field_batch_size)

# =====================================================================================

    def get_field_batch_size(self) -> Optional[int]:
        """
        Get the number of level set fields processed together.

        Returns
        -------
        field_batch_size : int or None
            Number of fields per batch, None if all fields are processed at once.
        """
        return self._field_batch_size

# =====================================================================================

    def _get_field_batches(self, indices: np.ndarray) -> List[np.ndarray]:
        """
        Split field indices into batches of at most `field_batch_size` fields.
        """
        if indices.size == 0:
            return []
        b = indices.size if self._field_batch_size is None else self._field_batch_size
        return [indices[i:i + b] for i in range(0, indices.size, b)]

# =====================================================================================

    def set_contact_condition(self, contact_condition: str) -> None:
        """
        Set the condition where interfaces between mobile domains meet immobile domains.

        Parameters
        ----------
        contact_condition : str
            'neumann' extends every mobile level set into the immobile domains,
            constant along the normal of the immobile surface, which is a
            homogeneous Neumann condition (zero normal derivative). Interfaces
            then meet immobile surfaces at 90 degrees, which is the equilibrium
            angle when both mobile domains have the same interface energy against
            the immobile domain. 'pinned' holds the mobile level sets inside the
            immobile domains at fixed values (a Dirichlet condition), so the lines
            where interfaces meet immobile surfaces stay in place. The fixed values
            are those of the fields inside the immobile domains when the condition
            first acts after `set_phi()`. To pin interfaces at chosen positions,
            continue the mobile domains into the immobile domains with the
            `pinned_labels` argument of `do_sdf()`. 'none' applies no condition.
        """
        cc = str(contact_condition).lower()
        if cc not in ('neumann', 'pinned', 'none'):
            raise ValueError("contact_condition must be 'neumann', 'pinned' or 'none'")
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
        if self._contact_condition != 'pinned':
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

        With 'neumann', the fields are extended constant along the normal of the
        immobile surface. The extension equation `q_tau + n . grad q = 0`, with
        `n` pointing into the immobile region, is solved by upwind differences in
        a layer a few grid spacings deep. With 'pinned', the fields are reset to
        their pinned values.
        """
        if self._contact_condition == 'pinned':
            self._apply_pinning(u, batch)
            return
        if self._contact_condition != 'neumann':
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
        same book) is added.

        Returns
        -------
        dtime : float
            Automatic time step.
        """
        mg = self._get_reduced_mobility()
        mg_max = float(torch.max(mg)) if isinstance(mg, torch.Tensor) else float(mg)
        rate = sum(2.0 * mg_max / h ** 2 for h in self._ddiv)
        if self._stored_maps is not None:
            rate += self._stored_maps['vmax'] / float(np.min(self._ddiv))
        return self._cfl / rate

# =====================================================================================

    def _get_rhs(self, phi: torch.Tensor) -> torch.Tensor:
        """
        Right hand side of the level set evolution for mobile fields.
        """
        if self._curvature_form == 'laplacian':
            term = self.get_laplacian(phi)
        else:
            term = self.get_curvature_flow_term(phi)
        rhs = term.mul_(self._get_reduced_mobility())
        if self._anisotropy_form == 'gradient' and isinstance(self._interface_energy, torch.Tensor):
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
            sel = fields == int(k)
            if not bool(sel.any()):
                continue
            grad = self.get_gradient(self._phi_d[k])
            gk = torch.stack([g.reshape(-1)[P] for g in grad], dim=1)
            nk = -gk / torch.clamp(torch.linalg.norm(gk, dim=1, keepdim=True), min=1.0e-12)
            normals = torch.where(sel[:, :, None], nk[:, None, :], normals)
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
            return np.asarray(self._energy_fn(dom[:, r], dom[:, s], n), dtype=float) * np.ones(len(idx))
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
            pointing from domain_a into domain_b, shape (n, ndim)).
        """
        h = float(np.max(self._ddiv))
        w = 1.5 * h if width is None else float(width)
        mob = np.flatnonzero(self._field_mobile)
        v1 = torch.full(self._phi_d.shape[1:], -float('inf'), dtype=self._dtype_gpu, device=self._device)
        v2 = v1.clone()
        i1 = torch.full(v1.shape, -1, dtype=torch.long, device=self._device)
        i2 = i1.clone()
        for k in mob:
            v = self._phi_d[k]
            larger = v > v1
            second = (~larger) & (v > v2)
            v2 = torch.where(larger, v1, torch.where(second, v, v2))
            i2 = torch.where(larger, i1, torch.where(second, torch.full_like(i2, int(k)), i2))
            v1 = torch.where(larger, v, v1)
            i1 = torch.where(larger, torch.full_like(i1, int(k)), i1)
        zone = ((v1 - v2) < 2.0 * w) & (v1 > -w)
        P = torch.nonzero(zone.reshape(-1)).reshape(-1)
        own = i1.reshape(-1)[P]
        neighbor = i2.reshape(-1)[P]

        normals, values = {}, {}
        n_own = torch.zeros((P.numel(), self._ndim), dtype=self._dtype_gpu, device=self._device)
        for k in mob:
            grad = self.get_gradient(self._phi_d[k])
            gk = torch.stack([g.reshape(-1)[P] for g in grad], dim=1)
            nk = -gk / torch.clamp(torch.linalg.norm(gk, dim=1, keepdim=True), min=1.0e-12)
            normals[k] = nk
            values[k] = self._phi_d[k].reshape(-1)[P]
            n_own = torch.where((own == int(k))[:, None], nk, n_own)
        best = torch.full((P.numel(),), float('inf'), dtype=self._dtype_gpu, device=self._device)
        for k in mob:
            valid = (own != int(k)) & (values[k] > -w)
            dot = (n_own * normals[k]).sum(dim=1)
            better = valid & (dot < best)
            neighbor = torch.where(better, torch.full_like(neighbor, int(k)), neighbor)
            best = torch.where(better, dot, best)

        # Domains at the point and across the interface, from the domain map
        dm = self.get_domain_map()
        idx = P.cpu().numpy()
        n_np = n_own.cpu().numpy().astype(float)
        nb_np = neighbor.cpu().numpy()
        coords = np.array(np.unravel_index(idx, tuple(self._ndiv)))
        dom_a = dm.reshape(-1)[idx]
        field_of = np.full(int(self._domain_ids.max()) + 2, -1)
        field_of[self._domain_ids] = self._domain_field
        dom_b = np.full(idx.size, -1, dtype=np.int64)
        samples = []
        for t in (1.0, 1.5, 2.0, 2.5):
            q = []
            for a in range(self._ndim):
                qa = coords[a] + np.rint(t * h * n_np[:, a] / self._ddiv[a]).astype(int)
                n = int(self._ndiv[a])
                qa = np.mod(qa, n) if self._bc[a] == 'PERIODIC' else np.clip(qa, 0, n - 1)
                q.append(qa)
            samples.append(dm[tuple(q)])
        for dq in samples:
            hit = (dom_b < 0) & (dq >= 0) & (dq != dom_a) & (field_of[np.clip(dq, 0, None)] == nb_np)
            dom_b[hit] = dq[hit]
        for dq in samples:
            hit = (dom_b < 0) & (dq >= 0) & (dq != dom_a)
            dom_b[hit] = dq[hit]
        ok = (dom_a >= 0) & (dom_b >= 0)
        return {'index': idx[ok], 'domain_a': dom_a[ok], 'domain_b': dom_b[ok], 'normal': n_np[ok]}

# =====================================================================================

    def _extend_to_grid(self, index: np.ndarray, values: np.ndarray) -> torch.Tensor:
        """
        Extend values given at interface points to the whole grid.

        Every grid point takes the value of the nearest interface point, after
        which `property_smoothing` passes of neighbor averaging are applied.
        """
        field = self.to_device(np.asarray(values, dtype=float)[self._get_nearest_index(index)])
        for _ in range(self._property_smoothing):
            avg = torch.zeros_like(field)
            for a in range(self._ndim):
                avg.add_(self.get_shifted(field, a, 1) + self.get_shifted(field, a, -1))
            field = 0.5 * field + 0.5 * avg / (2 * self._ndim)
        return field

# =====================================================================================

    def _get_nearest_index(self, index: np.ndarray) -> np.ndarray:
        """
        For every grid point, the position in `index` (flat grid indices) of the nearest listed point.

        Periodic axes are honored. The result has the shape of the grid.
        """
        pos = np.full(int(np.prod(self._ndiv)), -1, dtype=np.int64)
        pos[index] = np.arange(len(index))
        pos = pos.reshape(tuple(self._ndiv))
        pads = self._get_pad_width(self._get_band_distance() or 6.0 * float(np.max(self._ddiv)))
        if any(p[0] for p in pads):
            pos = np.pad(pos, pads, mode='wrap')
        _, inds = ndi.distance_transform_edt(pos < 0, return_indices=True)
        return self._crop(pos[tuple(inds)], pads)

# =====================================================================================

    def do_property_update(self) -> None:
        """
        Evaluate interface energy and mobility fields from their functions.

        The domains on either side of the interfaces are identified by
        `get_interface_neighbors()`. The energy and mobility functions given to
        `set_interface_energy()` and `set_interface_mobility()` are evaluated at
        the interface points and extended to the whole grid, and so are the
        stored energy differences given by `set_stored_energy()`. With the
        'stiffness' form, the interface stiffness is evaluated as well, by finite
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
        nb = self.get_interface_neighbors()
        a, b, n, idx = nb['domain_a'], nb['domain_b'], nb['normal'], nb['index']
        if idx.size == 0:
            self._stored_maps = None
            self._properties_valid = True
            return
        if self._mobility_fn is not None:
            self._interface_mobility = self._extend_to_grid(idx, np.asarray(self._mobility_fn(a, b, n), dtype=float))
        if self._energy_fn is not None:
            self._junction_weights = None
            gamma = np.asarray(self._energy_fn(a, b, n), dtype=float)
            self._interface_energy = self._extend_to_grid(idx, gamma)
            self._energy_grad_d = None
            if self._anisotropy_form == 'stiffness':
                dth = 0.05
                c, s_ = np.cos(dth), np.sin(dth)
                n_p = np.stack([c * n[:, 0] - s_ * n[:, 1], s_ * n[:, 0] + c * n[:, 1]], axis=1)
                n_m = np.stack([c * n[:, 0] + s_ * n[:, 1], -s_ * n[:, 0] + c * n[:, 1]], axis=1)
                stiffness = gamma + (np.asarray(self._energy_fn(a, b, n_p)) - 2.0 * gamma
                                     + np.asarray(self._energy_fn(a, b, n_m))) / dth ** 2
                low = stiffness < 0.05 * gamma
                if np.any(low):
                    print(f"Warning: negative or small interface stiffness at {int(low.sum())} points was raised to 0.05 gamma (the anisotropy makes the problem ill posed there)")
                    stiffness = np.maximum(stiffness, 0.05 * gamma)
                self._stiffness_d = self._extend_to_grid(idx, stiffness)
        if self._stored_energy is not None:
            self._stored_maps = self._get_stored_energy_maps(nb)
        self._properties_valid = True
        if self._verbose:
            print(f'Property update at {idx.size} interface points: {time.time() - tstart:.3f} s')

# =====================================================================================

    def do_step_update(self) -> None:
        """
        Advance all mobile level set fields by one time step.

        The interfaces move by curvature, with local mobility and energy, and by
        stored energy differences if these are set with `set_stored_energy()`. Immobile fields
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
        pin_mask = self._get_contact_cache()[0] if self._contact_condition == 'pinned' else None

        # Constraint residual S = sum_j H(phi_j) - 1 for the 'Source' and 'Lagrange' corrections
        method = self._correction_method
        residual = self._get_constraint_residual() if method in ('SOURCE', 'LAGRANGE') else None
        if method == 'SOURCE':
            mg = self._get_reduced_mobility()
            mg_max = float(torch.max(mg)) if isinstance(mg, torch.Tensor) else float(mg)
            source_scale = self._source_strength * np.sqrt(mg_max / dt)
            weight_maps = self._get_source_weight_maps()
            junction_maps = self._get_junction_weight_maps()
        q1 = q2 = 0.0
        width = float(np.min(self._ddiv))

        def rhs_fn(v, batch, first_stage):
            nonlocal q1, q2
            r = self._get_rhs(v)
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

        for batch in self._get_field_batches(np.flatnonzero(self._field_mobile)):
            contiguous = batch[-1] - batch[0] + 1 == batch.size
            if contiguous:
                u = self._phi_d[int(batch[0]):int(batch[-1]) + 1]   # view, updated in place
            else:
                index = torch.as_tensor(batch, device=self._device)
                u = self._phi_d[index]                              # copy, written back below
            self._apply_contact_condition(u, batch)
            if self._update_scheme == 'euler':
                u_new = u + dt * rhs_fn(u, batch, True)
            elif self._update_scheme == 'rk2':
                u1 = u + dt * rhs_fn(u, batch, True)
                u_new = 0.5 * u + 0.5 * (u1 + dt * rhs_fn(u1, batch, False))
                del u1
            else:
                u1 = u + dt * rhs_fn(u, batch, True)
                u2 = 0.75 * u + 0.25 * (u1 + dt * rhs_fn(u1, batch, False))
                del u1
                u_new = u / 3.0 + 2.0 / 3.0 * (u2 + dt * rhs_fn(u2, batch, False))
                del u2
            if contiguous:
                u.copy_(u_new)
            else:
                self._phi_d[index] = u_new
            del u, u_new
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

        Every reinitialization moves the zero contour slightly, by an amount of
        order `h^2 kappa`, while an explicit time step moves it by only about
        `0.1 h^2 kappa`. Reinitializing after every time step therefore changes
        the effective mobility by an amount that does not decrease with grid
        refinement (about 20 percent for a shrinking circle). With the default
        'full' curvature form, reinitialization every 10 to 20 steps gives an
        area shrinkage rate within one percent of the exact value. The
        'laplacian' form needs signed distance functions at every step and is
        therefore more sensitive to this error.
        """
        if self._phi_d is None:
            raise RuntimeError("No level set fields set, call set_phi() first")
        if self._verbose:
            tstart = time.time()
        method = self._reinit_method if method is None else str(method).upper()
        band = self._get_band_distance(band_width)
        targets = np.flatnonzero(self._field_mobile) if fields is None else [k for k in fields if self._field_mobile[k]]
        for k in targets:
            if method == 'PDE':
                self._phi_d[k] = self._reinit_pde(self._phi_d[k], band)
            elif method == 'FSM':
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
        return torch.where(a * b > 0, torch.where(torch.abs(a) < torch.abs(b), a, b), torch.zeros_like(a))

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

    def _reinit_pde(self, phi0: torch.Tensor, band: Optional[float]) -> torch.Tensor:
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
        """
        h = [float(v) for v in self._ddiv]
        dtau = 0.5 / float(np.sum(1.0 / self._ddiv))
        if self._reinit_iterations is not None:
            n_iter = int(self._reinit_iterations)
        else:
            reach = band if band is not None else float(np.max(self._domain_size)) * 0.5
            n_iter = int(np.ceil(reach / dtau)) + 4

        s = torch.sign(phi0)
        inf = float('inf')
        theta_p, theta_m = [], []
        local = torch.ones_like(phi0)
        for a in range(self._ndim):
            p, m = self.get_shifted(phi0, a, 1), self.get_shifted(phi0, a, -1)
            pp, mm = self.get_shifted(phi0, a, 2), self.get_shifted(phi0, a, -2)
            d2_0, d2_p, d2_m = p - 2.0 * phi0 + m, pp - 2.0 * p + phi0, phi0 - 2.0 * m + mm
            cross_p, cross_m = phi0 * p < 0, phi0 * m < 0
            tp = torch.where(cross_p, self._get_crossing_fraction(phi0, p, self._minmod(d2_0, d2_p)), torch.full_like(phi0, inf))
            tm = torch.where(cross_m, self._get_crossing_fraction(phi0, m, self._minmod(d2_0, d2_m)), torch.full_like(phi0, inf))
            tp = torch.clamp(tp, min=1.0e-3)
            tm = torch.clamp(tm, min=1.0e-3)
            theta_p.append(tp)
            theta_m.append(tm)
            local = torch.minimum(local, torch.minimum(tp, tm))
        dtau_local = dtau * local
        positive = s > 0

        tol = 1.0e-4 * float(np.min(self._ddiv)) * dtau
        in_band = torch.abs(phi0) < (band if band is not None else float('inf'))
        phi = phi0.clone()
        for it in range(n_iter):
            acc = torch.zeros_like(phi)
            for a in range(self._ndim):
                p, m = self.get_shifted(phi, a, 1), self.get_shifted(phi, a, -1)
                pp, mm = self.get_shifted(phi, a, 2), self.get_shifted(phi, a, -2)
                d2_0, d2_p, d2_m = p - 2.0 * phi + m, pp - 2.0 * p + phi, phi - 2.0 * m + mm
                c_p, c_m = self._minmod(d2_0, d2_p), self._minmod(d2_0, d2_m)
                tp, tm = theta_p[a], theta_m[a]
                cross_p, cross_m = torch.isfinite(tp), torch.isfinite(tm)
                tp_f = torch.where(cross_p, tp, torch.ones_like(tp))
                tm_f = torch.where(cross_m, tm, torch.ones_like(tm))
                dp = torch.where(cross_p, -phi / (tp_f * h[a]) - tp_f * c_p / (2.0 * h[a]),
                                 (p - phi) / h[a] - c_p / (2.0 * h[a]))
                dm = torch.where(cross_m, phi / (tm_f * h[a]) + tm_f * c_m / (2.0 * h[a]),
                                 (phi - m) / h[a] + c_m / (2.0 * h[a]))
                branch_pos = torch.maximum(torch.clamp(dm, min=0.0) ** 2, torch.clamp(dp, max=0.0) ** 2)
                branch_neg = torch.maximum(torch.clamp(dm, max=0.0) ** 2, torch.clamp(dp, min=0.0) ** 2)
                acc.add_(torch.where(positive, branch_pos, branch_neg))
            update = dtau_local * s * (torch.sqrt(acc) - 1.0)
            phi = phi - update
            # Stop early once the field has converged in the band (checked every 4 iterations)
            if it % 4 == 3 and float(torch.max(torch.abs(update) * in_band)) < tol:
                break
        return phi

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

    def _label_components(self, mask: np.ndarray) -> tuple:
        """
        Connected components of a mask, joined across periodic boundaries.
        """
        lab, n = ndi.label(mask)
        if n == 0:
            return lab, 0
        parent = np.arange(n + 1)
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a in range(self._ndim):
            if self._bc[a] != 'PERIODIC':
                continue
            first = np.take(lab, 0, axis=a)
            last  = np.take(lab, -1, axis=a)
            both = (first > 0) & (last > 0)
            for p, q in zip(first[both], last[both]):
                rp, rq = find(p), find(q)
                if rp != rq:
                    parent[max(rp, rq)] = min(rp, rq)
        roots = np.array([find(x) for x in range(n + 1)])
        uniq, relabel = np.unique(roots, return_inverse=True)
        lab = relabel[lab]
        return lab, uniq.size - 1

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
        phi = self.get_phi()
        field_of_point = np.argmax(phi, axis=0)
        positive = np.max(phi, axis=0) > 0
        imm = np.flatnonzero(~self._field_mobile)
        if imm.size:
            in_imm = phi[imm].max(axis=0) > 0
            field_of_point = np.where(in_imm, imm[np.argmax(phi[imm], axis=0)], field_of_point)
        domain_map = np.full(tuple(self._ndiv), -1, dtype=np.int64)
        prev = self._domain_map_prev if self._domain_map_prev is not None else self._domain_map0
        n_fields = phi.shape[0]
        for k in range(n_fields):
            ids_k = self._domain_ids[self._domain_field == k]
            region = (field_of_point == k) & positive
            if ids_k.size == 0 or not region.any():
                continue
            if ids_k.size == 1:
                domain_map[region] = ids_k[0]
                continue
            lab, n = self._label_components(region)
            sel = lab > 0
            comp = lab[sel]
            comp_to_id = np.full(n + 1, -1, dtype=np.int64)
            if prev is not None:
                p = prev[sel]
                ok = np.isin(p, ids_k)
                if ok.any():
                    pairs, counts = np.unique(np.stack([comp[ok], p[ok]]), axis=1, return_counts=True)
                    order = np.lexsort((-counts, pairs[0]))
                    pairs, counts = pairs[:, order], counts[order]
                    first = np.concatenate([[True], pairs[0, 1:] != pairs[0, :-1]])
                    comp_to_id[pairs[0, first]] = pairs[1, first]
                    # Coalescence check, a second domain covering a sizable part of a component
                    size = np.bincount(comp, minlength=n + 1)
                    second = ~first
                    for c, d, cnt in zip(pairs[0, second], pairs[1, second], counts[second]):
                        if cnt > 0.2 * size[c] and cnt > 4:
                            print(f"Warning: domains {comp_to_id[c]} and {d} in field {k} may have coalesced, call do_recoloring() more often")
            domain_map[sel] = comp_to_id[comp]
            # Fragments without a match get the ID of the nearest matched domain of the field
            unmatched = sel & (domain_map == -1)
            matched = region & (domain_map >= 0)
            if unmatched.any() and matched.any():
                _, inds = ndi.distance_transform_edt(~matched, return_indices=True)
                nearest = domain_map[tuple(inds)]
                domain_map[unmatched] = nearest[unmatched]
        self._domain_map_prev = domain_map
        return domain_map

# =====================================================================================

    def _get_distance_to_mask(self, mask: np.ndarray, band: float) -> np.ndarray:
        """
        Unsigned distance to a mask (zero inside), exact within `band`, honoring periodic axes.
        """
        pads = self._get_pad_width(band)
        m = np.pad(mask, pads, mode='wrap') if any(p[0] for p in pads) else mask
        if not m.any():
            return np.full(mask.shape, np.inf)
        d = ndi.distance_transform_edt(~m, sampling=self._ddiv)
        return self._crop(d, pads)

# =====================================================================================

    def _move_domain(self, domain_index: int, new_field: int, domain_map: np.ndarray, band: float) -> None:
        """
        Move one domain from its current field to another field.

        In the new field, the domain gets the values of the old field at points
        that are closer to it than to any other domain of the old field. Elsewhere
        within `band` of the domain, the signed distance from its pixel or voxel
        mask is used. The new field takes the maximum of its own values and these.
        In the old field, the points closer to the moved domain get the signed
        distance from the masks of the remaining domains of that field. Both
        fields should be reinitialized afterwards.
        """
        d_id = self._domain_ids[domain_index]
        old_field = int(self._domain_field[domain_index])
        mask = domain_map == d_id
        others = np.isin(domain_map, self._domain_ids[(self._domain_field == old_field) & (self._domain_ids != d_id)])
        h = float(np.max(self._ddiv))
        half = 0.5 * float(np.min(self._ddiv))
        reach = band + 2.0 * h
        dist = self._get_distance_to_mask(mask, reach)
        region = dist <= band + h
        if others.any():
            dist_others = self._get_distance_to_mask(others, reach)
        else:
            dist_others = np.full(mask.shape, np.inf)
        closer = region & (dist < dist_others)
        if new_field >= self._phi_d.shape[0]:
            fill = torch.full((1, *self._phi_d.shape[1:]), -band, dtype=self._dtype_gpu, device=self._device)
            self._phi_d = torch.cat([self._phi_d, fill], dim=0).contiguous()
            self._field_mobile = np.append(self._field_mobile, True)
        self._pinned_values = None
        self._junction_weights = None
        self._invalidate_stored_maps()
        old_vals = self._phi_d[old_field]
        closer_d = torch.as_tensor(closer, device=self._device)
        region_d = torch.as_tensor(region, device=self._device)
        fallback = self.to_device(np.clip(-(dist - half), -band, band))
        values = torch.where(closer_d, old_vals, fallback)
        self._phi_d[new_field] = torch.where(region_d, torch.maximum(self._phi_d[new_field], values), self._phi_d[new_field])
        old_fill = self.to_device(np.clip(-(dist_others - half), -band, band))
        self._phi_d[old_field] = torch.where(closer_d, old_fill, old_vals)
        self._domain_field[domain_index] = new_field

# =====================================================================================

    def do_recoloring(self, separation: Optional[int] = None, reinitialize: bool = True) -> int:
        """
        Reassign domains to level set fields to prevent coalescence.

        With coloring, several domains share a level set field. During the
        evolution, topological changes can bring two domains of the same field
        close to each other, and they would merge if they came into contact.
        This function finds pairs of mobile domains in the same field whose
        distance in the current adjacency graph is at most `separation`, and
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
        present_ids, volumes = np.unique(domain_map[domain_map >= 0], return_counts=True)
        index_of = {int(d): i for i, d in enumerate(self._domain_ids)}
        vol = {int(d): int(v) for d, v in zip(present_ids, volumes)}

        # Conflict graph from the adjacency of the present domains
        pairs = self.get_label_adjacency(domain_map)
        pairs = pairs[(pairs[:, 0] >= 0) & (pairs[:, 1] >= 0)]
        n = present_ids.size
        if n == 0 or pairs.shape[0] == 0:
            return 0
        rows = np.searchsorted(present_ids, pairs[:, 0])
        cols = np.searchsorted(present_ids, pairs[:, 1])
        adj = sparse.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)).tocsr()
        adj = ((adj + adj.T) > 0).astype(np.int32)
        conflict = adj.copy()
        power = adj.copy()
        for _ in range(separation - 1):
            power = ((power @ adj) > 0).astype(np.int32)
            conflict = ((conflict + power) > 0).astype(np.int32)
        conflict.setdiag(0)
        conflict.eliminate_zeros()
        conflict = conflict.tolil()

        def field_of(i):
            return int(self._domain_field[index_of[int(present_ids[i])]])

        def mobile(i):
            return bool(self._domain_mobile[index_of[int(present_ids[i])]])

        band = self._get_band_distance()
        if band is None:
            band = 6.0 * float(np.max(self._ddiv))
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
                self._move_domain(index_of[int(present_ids[m])], target, domain_map, band)
                moved += 1
        if moved and reinitialize:
            self.do_reinitialization(fields=sorted(changed_fields))
        if self._verbose:
            print(f'Recoloring moved {moved} domains in {time.time() - tstart:.3f} s, {self._phi_d.shape[0]} fields in use')
        return moved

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
        self._mirror_index_cache = {}
        if self._device.type == 'cuda':
            torch.cuda.empty_cache()
