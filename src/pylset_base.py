# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import numpy as np
import datetime
import torch
from typing import Union, List, Dict, Any, Tuple, Optional
from pylset_grid import setup_grid

class setup_base(setup_grid):

    def __init__(self, domain_size: np.ndarray, ndiv: np.ndarray, config: Dict[str, Any]) -> None:
        """
        Initialize the base level set setup with grid, device and precision settings.

        Parameters
        ----------
        domain_size : ndarray of float, shape (ndim,)
            Physical size of the domain along each axis.
        ndiv : ndarray of int, shape (ndim,)
            Number of grid points along each axis.
        config : dict
            Configuration parameters as key-value pairs. See the
            [pyLSET overview](core.md) for the complete list.

        Raises
        ------
        ValueError
            If `dtype_gpu` is not torch.float32 or torch.float64.
        ValueError
            If a GPU is requested but none is available.
        """

        # Initiate the inherited grid class
        # =================================
        bc = [config['bc_x'], config['bc_y'], config['bc_z']]
        super().__init__(domain_size, ndiv, bc=bc)

        # Handle input arguments
        # ======================
        self._dtype_cpu               = config['dtype_cpu']
        self._dtype_gpu               = config['dtype_gpu']
        self._device_number           = config['device_number']
        self._device_type             = config['device_type']
        self._set_num_threads         = config['torch_threads']
        self._set_num_interop_threads = config['torch_threads_interop']
        self._verbose                 = config['verbose']

        if self._dtype_gpu not in (torch.float32, torch.float64):
            raise ValueError("dtype_gpu must be torch.float32 or torch.float64")

        # Set computing environment (CPU/GPU)
        # ===================================
        n_gpu = torch.cuda.device_count()
        if self._device_type.upper() == 'GPU':
            if n_gpu == 0:
                raise ValueError(f'No GPU available, but GPU requested: device_number={self._device_number}')
            self._device = torch.device(f'cuda:{self._device_number}')
            torch.cuda.set_device(self._device_number)
            if self._verbose:
                props = torch.cuda.get_device_properties(self._device_number)
                print(f'GPU {self._device_number}: {props.name}, {round(props.total_memory/1024**3, 2)} GB')
            torch.cuda.empty_cache()
        elif self._device_type.upper() == 'CPU':
            self._device = torch.device('cpu')
            torch.set_num_threads(self._set_num_threads)
            try:
                if torch.get_num_interop_threads() != self._set_num_interop_threads:
                    torch.set_num_interop_threads(self._set_num_interop_threads)
            except RuntimeError:
                # The number of interop threads can only be set once per process
                pass
            if self._verbose:
                print(f"Using {self._set_num_threads} CPU threads.")
        else:
            raise ValueError(f"device_type must be 'cpu' or 'gpu', got '{self._device_type}'")
        if self._verbose:
            print(f'Using device: {self._device}')

        # Cache for index tensors used by mirror boundary conditions
        # ==========================================================
        self._mirror_index_cache = {}

# =====================================================================================

    def set_verbose(self, verbose: bool) -> None:
        """
        Set the verbosity level.

        Parameters
        ----------
        verbose : bool
            True to print timing and status information.
        """
        self._verbose = verbose

# =====================================================================================

    def get_verbose(self) -> bool:
        """
        Get the verbosity level.

        Returns
        -------
        verbose : bool
            Current verbosity flag.
        """
        return self._verbose

# =====================================================================================

    def get_dtype_cpu(self) -> type:
        """
        Get the NumPy floating point type used for host arrays.

        Returns
        -------
        dtype_cpu : type
            NumPy floating point type.
        """
        return self._dtype_cpu

# =====================================================================================

    def get_dtype_gpu(self) -> torch.dtype:
        """
        Get the PyTorch floating point type used for device tensors.

        Returns
        -------
        dtype_gpu : torch.dtype
            torch.float32 or torch.float64.
        """
        return self._dtype_gpu

# =====================================================================================

    def get_device(self) -> torch.device:
        """
        Get the PyTorch device used for computations.

        Returns
        -------
        device : torch.device
            CPU or CUDA device.
        """
        return self._device

# =====================================================================================

    def get_time_stamp(self) -> str:
        """
        Get a time stamp string.

        Returns
        -------
        time_stamp : str
            Current date and time as 'YYYY-MM-DD HH:MM:SS'.
        """
        return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

# =====================================================================================

    def to_device(self, array: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        Copy an array to the computing device with the device precision.

        Parameters
        ----------
        array : ndarray or torch.Tensor
            Array to copy.

        Returns
        -------
        tensor : torch.Tensor
            Contiguous tensor on the computing device.
        """
        if isinstance(array, torch.Tensor):
            return array.to(device=self._device, dtype=self._dtype_gpu).contiguous()
        return torch.as_tensor(np.ascontiguousarray(array), dtype=self._dtype_gpu, device=self._device).contiguous()

# =====================================================================================

    def to_host(self, tensor: torch.Tensor) -> np.ndarray:
        """
        Copy a device tensor to a NumPy array with the host precision.

        Parameters
        ----------
        tensor : torch.Tensor
            Tensor to copy.

        Returns
        -------
        array : ndarray
            Host copy of the tensor.
        """
        return tensor.detach().cpu().numpy().astype(self._dtype_cpu, copy=False)

# =====================================================================================

    def _get_mirror_index(self, axis: int, step: int, n: int, device: torch.device) -> torch.Tensor:
        """
        Get the gather index for a shift by `step` cells under mirror boundary conditions.

        Values are stored at cell centers, so the mirror ghost values are
        `f[-1] = f[0]`, `f[-2] = f[1]`, `f[n] = f[n-1]` and so on (even reflection
        about the domain face).
        """
        key = (axis, step, n, str(device))
        idx = self._mirror_index_cache.get(key)
        if idx is None:
            i = np.arange(n) + step
            i = np.where(i < 0, -i - 1, i)
            i = np.where(i > n - 1, 2 * n - 1 - i, i)
            idx = torch.as_tensor(i, dtype=torch.long, device=device)
            self._mirror_index_cache[key] = idx
        return idx

# =====================================================================================

    def get_shifted(self, f: torch.Tensor, axis: int, step: int) -> torch.Tensor:
        """
        Shift a field along a spatial axis, honoring the boundary condition of that axis.

        The returned tensor `g` satisfies `g[..., i, ...] = f[..., i + step, ...]`,
        with indices outside the domain mapped by the periodic or mirror condition.
        The spatial axes are the last `ndim` dimensions of `f`, so leading
        dimensions (for example a stack of level set fields) are allowed.

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.
        axis : int
            Spatial axis, 0 for x, 1 for y and 2 for z.
        step : int
            Shift in grid points. Positive values fetch the neighbor in the positive direction.

        Returns
        -------
        g : torch.Tensor
            Shifted field with the same shape as `f`.
        """
        dim = f.dim() - self._ndim + axis
        if self._bc[axis] == 'PERIODIC':
            return torch.roll(f, shifts=-step, dims=dim)
        idx = self._get_mirror_index(axis, step, f.shape[dim], f.device)
        return torch.index_select(f, dim, idx)

# =====================================================================================

    def get_dplus(self, f: torch.Tensor, axis: int) -> torch.Tensor:
        """
        Forward difference along an axis, `(f[i+1] - f[i])/h`.

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.
        axis : int
            Spatial axis.

        Returns
        -------
        d : torch.Tensor
            Forward difference.
        """
        return (self.get_shifted(f, axis, 1) - f) / self._ddiv[axis]

# =====================================================================================

    def get_dminus(self, f: torch.Tensor, axis: int) -> torch.Tensor:
        """
        Backward difference along an axis, `(f[i] - f[i-1])/h`.

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.
        axis : int
            Spatial axis.

        Returns
        -------
        d : torch.Tensor
            Backward difference.
        """
        return (f - self.get_shifted(f, axis, -1)) / self._ddiv[axis]

# =====================================================================================

    def get_gradient(self, f: torch.Tensor) -> List[torch.Tensor]:
        """
        Second order central difference gradient.

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.

        Returns
        -------
        grad : list of torch.Tensor
            One component per spatial axis.
        """
        return [(self.get_shifted(f, a, 1) - self.get_shifted(f, a, -1)) / (2.0 * self._ddiv[a])
                for a in range(self._ndim)]

# =====================================================================================

    def get_laplacian(self, f: torch.Tensor) -> torch.Tensor:
        """
        Second order central difference Laplacian.

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.

        Returns
        -------
        lap : torch.Tensor
            Laplacian of `f`.
        """
        lap = torch.zeros_like(f)
        for a in range(self._ndim):
            h2 = self._ddiv[a] ** 2
            lap.add_((self.get_shifted(f, a, 1) + self.get_shifted(f, a, -1) - 2.0 * f) / h2)
        return lap

# =====================================================================================

    def get_grad_norm_godunov(self, f: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
        """
        Upwind (Godunov) approximation of `|grad f|` for `f_t + a |grad f| = 0`.

        The upwind direction depends on the sign of the speed `a` (Osher and
        Fedkiw 2003, Section 6.2). Note that the pyLSET evolution equation
        `phi_t = V |grad phi|` corresponds to `a = -V`.

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.
        sign : torch.Tensor
            Sign of the speed `a`, broadcastable to `f`. Positive values select the
            branch for `a > 0`.

        Returns
        -------
        grad_norm : torch.Tensor
            Upwind approximation of `|grad f|`.
        """
        acc = torch.zeros_like(f)
        positive = sign > 0
        for a in range(self._ndim):
            dm = self.get_dminus(f, a)
            dp = self.get_dplus(f, a)
            branch_pos = torch.maximum(torch.clamp(dm, min=0.0) ** 2, torch.clamp(dp, max=0.0) ** 2)
            branch_neg = torch.maximum(torch.clamp(dm, max=0.0) ** 2, torch.clamp(dp, min=0.0) ** 2)
            acc.add_(torch.where(positive, branch_pos, branch_neg))
        return torch.sqrt(acc)

# =====================================================================================

    def _get_mixed_derivative(self, f: torch.Tensor, a: int, b: int) -> torch.Tensor:
        """
        Central difference approximation of the mixed derivative `d2f/(dx_a dx_b)`.
        """
        fp = self.get_shifted(f, a, 1)
        fm = self.get_shifted(f, a, -1)
        return (self.get_shifted(fp, b, 1) - self.get_shifted(fp, b, -1)
                - self.get_shifted(fm, b, 1) + self.get_shifted(fm, b, -1)) / (4.0 * self._ddiv[a] * self._ddiv[b])

# =====================================================================================

    def get_curvature_flow_term(self, f: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
        """
        Evaluate `|grad f| div(grad f / |grad f|)` with central differences.

        This is the right hand side of mean curvature flow, `phi_t = mu gamma |grad phi| div(grad phi/|grad phi|)`,
        written as `(|grad f|^2 lap f - grad f . H grad f) / |grad f|^2`, where `H` is the
        Hessian. For a signed distance function it equals the Laplacian of `f`.

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.
        eps : float, optional
            Regularization of `|grad f|^2` in the denominator.

        Returns
        -------
        term : torch.Tensor
            Curvature flow term.
        """
        # Neighbor values are computed once and reused for all derivatives
        fp = [self.get_shifted(f, a, 1) for a in range(self._ndim)]
        fm = [self.get_shifted(f, a, -1) for a in range(self._ndim)]
        grad = [(fp[a] - fm[a]) / (2.0 * self._ddiv[a]) for a in range(self._ndim)]
        grad2 = torch.zeros_like(f)
        for g in grad:
            grad2.add_(g * g)
        num = torch.zeros_like(f)
        for a in range(self._ndim):
            faa = (fp[a] + fm[a] - 2.0 * f) / self._ddiv[a] ** 2
            num.add_(faa * (grad2 - grad[a] * grad[a]))
            for b in range(a + 1, self._ndim):
                fab = (self.get_shifted(fp[a], b, 1) - self.get_shifted(fp[a], b, -1)
                       - self.get_shifted(fm[a], b, 1) + self.get_shifted(fm[a], b, -1)) / (4.0 * self._ddiv[a] * self._ddiv[b])
                num.sub_(2.0 * grad[a] * grad[b] * fab)
        return num / torch.clamp(grad2, min=eps)

# =====================================================================================

    def get_mean_curvature(self, f: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
        """
        Mean curvature (sum of principal curvatures) of the level sets of `f`.

        With the pyLSET convention (positive inside) the outward normal is
        `n = -grad f / |grad f|` and the curvature `kappa = div n` is positive for a
        convex domain. For a circle of radius R, `kappa = 1/R`; for a sphere, `2/R`.

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.
        eps : float, optional
            Regularization of `|grad f|`.

        Returns
        -------
        kappa : torch.Tensor
            Mean curvature.
        """
        grad = self.get_gradient(f)
        grad2 = torch.zeros_like(f)
        for g in grad:
            grad2.add_(g * g)
        grad_norm = torch.sqrt(torch.clamp(grad2, min=eps))
        return -self.get_curvature_flow_term(f, eps=eps) / grad_norm

# =====================================================================================

    def get_normal(self, f: torch.Tensor, eps: float = 1.0e-12) -> List[torch.Tensor]:
        """
        Outward unit normal `n = -grad f / |grad f|` (pyLSET sign convention).

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.
        eps : float, optional
            Regularization of `|grad f|`.

        Returns
        -------
        n : list of torch.Tensor
            One component per spatial axis.
        """
        grad = self.get_gradient(f)
        grad2 = torch.zeros_like(f)
        for g in grad:
            grad2.add_(g * g)
        grad_norm = torch.sqrt(torch.clamp(grad2, min=eps))
        return [-g / grad_norm for g in grad]

# =====================================================================================

    def get_sign_smoothed(self, f: torch.Tensor, width: float) -> torch.Tensor:
        """
        Smoothed sign function `f / sqrt(f^2 + width^2)`.

        Parameters
        ----------
        f : torch.Tensor
            Field.
        width : float
            Smoothing width, usually one grid spacing.

        Returns
        -------
        s : torch.Tensor
            Smoothed sign of `f`.
        """
        return f / torch.sqrt(f * f + width * width)

# =====================================================================================

    def get_heaviside_smoothed(self, f: Union[np.ndarray, torch.Tensor], width: float) -> Union[np.ndarray, torch.Tensor]:
        """
        Smoothed Heaviside function of a level set field.

        `H = 0` for `f < -width`, `H = 1` for `f > width` and
        `H = (1 + f/width + sin(pi f/width)/pi)/2` in between (Osher and Fedkiw
        2003, eq. 1.22). The result has the type (NumPy or PyTorch) of the input.

        Parameters
        ----------
        f : ndarray or torch.Tensor
            Level set field, positive inside.
        width : float
            Half width of the smoothing zone.

        Returns
        -------
        H : ndarray or torch.Tensor
            Smoothed Heaviside function, between 0 and 1.
        """
        lib = torch if isinstance(f, torch.Tensor) else np
        x = lib.clip(f / width, -1.0, 1.0)
        return 0.5 * (1.0 + x + lib.sin(np.pi * x) / np.pi)

# =====================================================================================

    def _get_smooth_measure(self, phi: Union[np.ndarray, torch.Tensor], width: Optional[float]) -> Union[float, np.ndarray]:
        """
        Integral of the smoothed Heaviside function over the domain, for one or several fields.
        """
        if width is None:
            width = 1.5 * float(np.max(self._ddiv))
        cell = float(np.prod(self._ddiv))
        dims = tuple(range(-self._ndim, 0))
        if isinstance(phi, torch.Tensor):
            m = self.get_heaviside_smoothed(phi, width).sum(dim=dims) * cell
            m = m.detach().cpu().numpy()
        else:
            m = self.get_heaviside_smoothed(np.asarray(phi, dtype=float), width).sum(axis=dims) * cell
        return float(m) if np.ndim(m) == 0 else np.asarray(m)

# =====================================================================================

    def get_smooth_area(self, phi: Union[np.ndarray, torch.Tensor], width: Optional[float] = None) -> Union[float, np.ndarray]:
        """
        Area enclosed by the zero contour of a 2D level set field.

        The area is the integral of the smoothed Heaviside function of `phi`
        (`get_heaviside_smoothed()`). Unlike a count of positive grid points, it
        resolves changes in area far below one cell. For a signed distance
        function the smoothing gives a small systematic overestimate of curved
        areas, about `0.13 (width/R)^2` relative error for a circle of radius R.

        Parameters
        ----------
        phi : ndarray or torch.Tensor, shape ndiv or (n_fields, *ndiv)
            Level set field or stack of fields, positive inside.
        width : float, optional
            Half width of the smoothing zone. Defaults to 1.5 times the largest
            grid spacing.

        Returns
        -------
        area : float or ndarray
            Enclosed area, one value per field for a stack of fields.

        Raises
        ------
        ValueError
            If the grid is not 2D.
        """
        if self._ndim != 2:
            raise ValueError("get_smooth_area() is for 2D grids, use get_smooth_volume() in 3D")
        return self._get_smooth_measure(phi, width)

# =====================================================================================

    def get_smooth_volume(self, phi: Union[np.ndarray, torch.Tensor], width: Optional[float] = None) -> Union[float, np.ndarray]:
        """
        Volume enclosed by the zero contour of a 3D level set field.

        The volume is the integral of the smoothed Heaviside function of `phi`
        (`get_heaviside_smoothed()`). For a signed distance function the
        smoothing gives a small systematic overestimate of curved volumes, about
        `0.39 (width/R)^2` relative error for a sphere of radius R.

        Parameters
        ----------
        phi : ndarray or torch.Tensor, shape ndiv or (n_fields, *ndiv)
            Level set field or stack of fields, positive inside.
        width : float, optional
            Half width of the smoothing zone. Defaults to 1.5 times the largest
            grid spacing.

        Returns
        -------
        volume : float or ndarray
            Enclosed volume, one value per field for a stack of fields.

        Raises
        ------
        ValueError
            If the grid is not 3D.
        """
        if self._ndim != 3:
            raise ValueError("get_smooth_volume() is for 3D grids, use get_smooth_area() in 2D")
        return self._get_smooth_measure(phi, width)

# =====================================================================================

    def get_cubic_symmetry_operators(self) -> np.ndarray:
        """
        The 24 proper rotations of the cubic point group.

        Returns
        -------
        ops : ndarray, shape (24, 3, 3)
            Rotation matrices.
        """
        ops = []
        for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            for signs in np.array(np.meshgrid([1, -1], [1, -1], [1, -1], indexing='ij')).reshape(3, -1).T:
                m = np.zeros((3, 3))
                for r in range(3):
                    m[r, perm[r]] = signs[r]
                if np.isclose(np.linalg.det(m), 1.0):
                    ops.append(m)
        return np.array(ops)

# =====================================================================================

    def get_misorientation_angle(self, orientation_a: np.ndarray, orientation_b: np.ndarray,
                                 symmetry: Union[str, int] = 'cubic') -> np.ndarray:
        """
        Misorientation angle between pairs of crystal orientations.

        In 2D, orientations are angles (radians) and `symmetry` is the n-fold
        rotational symmetry of the crystal (an integer, for example 4 or 6, or
        'none'). In 3D, orientations are rotation matrices and `symmetry` is
        'cubic' or 'none'.

        Parameters
        ----------
        orientation_a, orientation_b : ndarray
            Shape (n,) of angles in 2D, or (n, 3, 3) of rotation matrices in 3D.
        symmetry : str or int, optional
            Crystal symmetry, see above.

        Returns
        -------
        theta : ndarray, shape (n,)
            Misorientation angle in radians, the smallest over symmetry equivalents.
        """
        a = np.asarray(orientation_a, dtype=float)
        b = np.asarray(orientation_b, dtype=float)
        if a.ndim == 1:
            d = np.abs(a - b)
            fold = 1 if str(symmetry).lower() == 'none' else int(symmetry)
            period = 2.0 * np.pi / fold
            d = np.mod(d, period)
            return np.minimum(d, period - d)
        delta = np.einsum('nij,nkj->nik', a, b)                      # R_a R_b^T
        ops = np.eye(3)[None] if str(symmetry).lower() == 'none' else self.get_cubic_symmetry_operators()
        traces = np.einsum('sij,nji->ns', ops, delta)                   # tr(S R_a R_b^T)
        cos_theta = np.clip((np.max(traces, axis=1) - 1.0) / 2.0, -1.0, 1.0)
        return np.arccos(cos_theta)

# =====================================================================================

    def get_read_shockley_energy(self, theta: np.ndarray, energy_max: float = 1.0,
                                 theta_max: float = np.radians(15.0), energy_min: float = 0.0) -> np.ndarray:
        """
        Read–Shockley interface energy as a function of misorientation.

        `gamma = energy_max (theta/theta_max)(1 - ln(theta/theta_max))` for
        `theta < theta_max` and `energy_max` above (Read and Shockley 1950). A
        lower bound `energy_min` avoids vanishing energies of nearly coincident
        orientations.

        Parameters
        ----------
        theta : ndarray
            Misorientation angle in radians.
        energy_max : float, optional
            Energy of high angle boundaries.
        theta_max : float, optional
            Transition angle in radians, 15 degrees by default.
        energy_min : float, optional
            Lower bound of the energy.

        Returns
        -------
        gamma : ndarray
            Interface energy.
        """
        x = np.clip(np.asarray(theta, dtype=float) / theta_max, 1.0e-12, None)
        gamma = np.where(x < 1.0, energy_max * x * (1.0 - np.log(x)), energy_max)
        return np.maximum(gamma, energy_min)

# =====================================================================================

    def get_sigmoidal_mobility(self, theta: np.ndarray, mobility_max: float = 1.0,
                               theta_max: float = np.radians(15.0), b: float = 5.0, n: float = 4.0) -> np.ndarray:
        """
        Sigmoidal interface mobility as a function of misorientation.

        `mu = mobility_max (1 - exp(-b (theta/theta_max)^n))`, which gives low
        mobility for low angle boundaries (Huang and Humphreys 2000).

        Parameters
        ----------
        theta : ndarray
            Misorientation angle in radians.
        mobility_max : float, optional
            Mobility of high angle boundaries.
        theta_max : float, optional
            Transition angle in radians, 15 degrees by default.
        b, n : float, optional
            Shape parameters, 5 and 4 by default.

        Returns
        -------
        mu : ndarray
            Interface mobility.
        """
        x = np.asarray(theta, dtype=float) / theta_max
        return mobility_max * (1.0 - np.exp(-b * x ** n))
