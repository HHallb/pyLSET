# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import numpy as np
import torch
import time
import os
from scipy import ndimage as ndi
from scipy import sparse
from typing import Union, List, Optional, Dict, Any, Sequence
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
        self.set_correction_method(cfg['correction_method'])
        self.set_interface_mobility(cfg['interface_mobility'])
        self.set_interface_energy(cfg['interface_energy'])

        # State variables
        # ===============
        self._phi_d          = None # Level set fields, shape (n_fields, *ndiv)
        self._field_mobile   = None # True for fields that are evolved
        self._time           = 0.0
        self._step           = 0
        self._domain_map_prev = None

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

    def set_interface_mobility(self, interface_mobility: Union[float, np.ndarray]) -> None:
        """
        Set the interface mobility.

        Parameters
        ----------
        interface_mobility : float or ndarray of shape ndiv
            A constant mobility or a field of local values. Local values give the
            "heterogeneous" formulation, in which the product of mobility and
            interface energy multiplies the curvature term.
        """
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

    def set_interface_energy(self, interface_energy: Union[float, np.ndarray]) -> None:
        """
        Set the interface energy.

        Parameters
        ----------
        interface_energy : float or ndarray of shape ndiv
            A constant energy or a field of local values.
        """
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
        Product of mobility and interface energy, scalar or field.
        """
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
            'PDE' (reinitialization equation with the subcell fix of Russo and
            Smereka 2000), 'FSM', 'FMM' (requires scikit-fmm) or 'Brute' (2D).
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
            'MBO' (Merriman, Bence and Osher 1994) or 'Losasso' (Losasso et al. 2006).
        """
        m = str(method).upper()
        if m not in ('MBO', 'LOSASSO', 'LAGRANGE', 'SOURCE'):
            raise ValueError("correction_method must be 'MBO' or 'Losasso'")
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
        Get the automatic time step for explicit integration of curvature flow.

        The forward Euler stability limit of the central difference Laplacian,
        `dt (sum_k 2 mu gamma / h_k^2) <= 1` (Osher and Fedkiw 2003, eq. 4.7), is
        multiplied by the safety factor `cfl`.

        Returns
        -------
        dtime : float
            Automatic time step.
        """
        mg = self._get_reduced_mobility()
        mg_max = float(torch.max(mg)) if isinstance(mg, torch.Tensor) else float(mg)
        rate = sum(2.0 * mg_max / h ** 2 for h in self._ddiv)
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
        return term.mul_(self._get_reduced_mobility())

# =====================================================================================

    def do_step_update(self) -> None:
        """
        Advance all mobile level set fields by one time step.

        Only curvature driven motion with local mobility and energy (the
        heterogeneous formulation) is included in this version. Immobile fields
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
        dt = self.get_dtime()
        if self._dtime is not None and self._dtime > self.get_stable_dtime() / self._cfl:
            print(f"Warning: dtime={self._dtime:.3e} exceeds the explicit stability limit {self.get_stable_dtime()/self._cfl:.3e}")

        for batch in self._get_field_batches(np.flatnonzero(self._field_mobile)):
            contiguous = batch[-1] - batch[0] + 1 == batch.size
            if contiguous:
                u = self._phi_d[int(batch[0]):int(batch[-1]) + 1]   # view, updated in place
            else:
                index = torch.as_tensor(batch, device=self._device)
                u = self._phi_d[index]                              # copy, written back below
            if self._update_scheme == 'euler':
                u_new = u + dt * self._get_rhs(u)
            elif self._update_scheme == 'rk2':
                u1 = u + dt * self._get_rhs(u)
                u_new = 0.5 * u + 0.5 * (u1 + dt * self._get_rhs(u1))
                del u1
            else:
                u1 = u + dt * self._get_rhs(u)
                u2 = 0.75 * u + 0.25 * (u1 + dt * self._get_rhs(u1))
                del u1
                u_new = u / 3.0 + 2.0 / 3.0 * (u2 + dt * self._get_rhs(u2))
                del u2
            if contiguous:
                u.copy_(u_new)
            else:
                self._phi_d[index] = u_new
            del u, u_new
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
            'PDE' (reinitialization equation of Sussman, Smereka and Osher 1994
            with the subcell fix of Russo and Smereka 2000), 'FSM' (fast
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
        if self._verbose:
            print(f'Time for reinitialization ({method}): {time.time() - tstart:.3f} s')

# =====================================================================================

    def _reinit_pde(self, phi0: torch.Tensor, band: Optional[float]) -> torch.Tensor:
        """
        Reinitialization equation with the subcell fix of Russo and Smereka (2000).

        Solves `phi_tau + S(phi0)(|grad phi| - 1) = 0` with Godunov upwinding and
        forward Euler pseudo time steps. At grid points next to the interface the
        update is replaced by `phi <- phi - (dtau/h)(S(phi0)|phi| - D)`, where
        `D = phi0/|grad phi0|` estimates the distance from the interface position
        given by `phi0`, so that the interface does not move.
        """
        h_min = float(np.min(self._ddiv))
        dtau  = 0.5 / float(np.sum(1.0 / self._ddiv))
        if self._reinit_iterations is not None:
            n_iter = int(self._reinit_iterations)
        else:
            reach = band if band is not None else float(np.max(self._domain_size)) * 0.5
            n_iter = int(np.ceil(reach / dtau)) + 2

        s = torch.sign(phi0)
        near = torch.zeros_like(phi0, dtype=torch.bool)
        grad2 = torch.zeros_like(phi0)
        eps = 1.0e-12 * h_min
        for a in range(self._ndim):
            p = self.get_shifted(phi0, a, 1)
            m = self.get_shifted(phi0, a, -1)
            near |= (phi0 * p < 0) | (phi0 * m < 0)
            # Central difference where it is reliable, the largest one sided difference
            # otherwise (Russo and Smereka 2000 use the largest of the three throughout,
            # which biases the interface position by O(h^2 kappa))
            delta = 0.5 * torch.abs(p - m)
            one_sided = torch.maximum(torch.abs(p - phi0), torch.abs(phi0 - m))
            delta = torch.where(delta < 0.5 * one_sided, one_sided, delta)
            grad2.add_((torch.clamp(delta, min=eps) / self._ddiv[a]) ** 2)
        dist = phi0 / torch.sqrt(grad2)

        phi = phi0.clone()
        for _ in range(n_iter):
            g = self.get_grad_norm_godunov(phi, s)
            far_update  = phi - dtau * s * (g - 1.0)
            near_update = phi - (dtau / h_min) * (s * torch.abs(phi) - dist)
            phi = torch.where(near, near_update, far_update)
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

        Immobile level sets are not changed and are not used as competitors in
        this version. The condition where interfaces meet immobile surfaces
        remains to be specified.

        Parameters
        ----------
        method : str, optional
            'MBO' or 'Losasso'. Defaults to the configuration value `correction_method`.
        report : bool, optional
            If True, return the void and overlap fractions before and after the correction.

        Returns
        -------
        result : dict or None
            With `report=True`, the keys 'void_before', 'overlap_before',
            'void_after' and 'overlap_after' give fractions of grid points.

        Raises
        ------
        NotImplementedError
            For the 'Lagrange' and 'Source' corrections, which are planned for a later version.
        """
        if self._phi_d is None:
            raise RuntimeError("No level set fields set, call set_phi() first")
        method = self._correction_method if method is None else str(method).upper()
        if method in ('LAGRANGE', 'SOURCE'):
            raise NotImplementedError(f"The '{method}' correction is planned for a later version of pyLSET")
        if method not in ('MBO', 'LOSASSO'):
            raise ValueError("correction method must be 'MBO' or 'Losasso'")

        idx = np.flatnonzero(self._field_mobile)
        result = None
        if report:
            result = {}
            result['void_before'], result['overlap_before'] = self.get_void_overlap()
        if idx.size >= 2:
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
