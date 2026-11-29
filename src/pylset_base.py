# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import numpy as np
import datetime
import torch
from typing import Union, List, Dict, Any, Tuple, Optional, Sequence
from pylset_grid import setup_grid

_COMPILED_CURVATURE = None


def _curvature_flow_padded(P, hs, nd: int, lead: int, eps: float):
    """
    Curvature flow term of `setup_base.get_curvature_flow_term()` from a field padded
    by one ghost layer, written for torch.compile (the same operations and order).
    """
    n = [P.shape[lead + b] - 2 for b in range(nd)]

    def at(*pairs):
        shift = [0] * nd
        for a, v in pairs:
            shift[a] += v
        return P[tuple([slice(None)] * lead + [slice(1 + shift[a], 1 + shift[a] + n[a]) for a in range(nd)])]
    grad = [(at((a, 1)) - at((a, -1))) / (2.0 * hs[a]) for a in range(nd)]
    grad2 = grad[0] * grad[0]
    for g in grad[1:]:
        grad2 = grad2 + g * g
    c = at()
    num = None
    for a in range(nd):
        faa = ((at((a, 1)) + at((a, -1))) - 2.0 * c) / (hs[a] ** 2)
        t = (grad2 - grad[a] * grad[a]) * faa
        num = t if num is None else num + t
        for b in range(a + 1, nd):
            fab = (((at((a, 1), (b, 1)) - at((a, 1), (b, -1))) - at((a, -1), (b, 1))) + at((a, -1), (b, -1))) \
                / (4.0 * hs[a] * hs[b])
            num = num - ((2.0 * grad[a]) * grad[b]) * fab
    return num / torch.clamp(grad2, min=eps)


_COMPILED_ADVECTION = None
_RECOMPILE_LIMIT = 64


def _compile(fn):
    """
    torch.compile with static shapes. Each grid shape, grid spacing and scheme gives
    its own compiled version, so torch's limit on the number of versions of a
    function (8 by default) is raised to `_RECOMPILE_LIMIT`. Beyond the limit torch
    silently runs the function uncompiled.
    """
    try:
        import torch._dynamo
        cfg = torch._dynamo.config
        name = 'recompile_limit' if hasattr(cfg, 'recompile_limit') else 'cache_size_limit'
        if getattr(cfg, name) < _RECOMPILE_LIMIT:
            setattr(cfg, name, _RECOMPILE_LIMIT)
    except (ImportError, AttributeError):                             # pragma: no cover
        pass
    return torch.compile(fn, dynamic=False)


_ADVECTION_WIDTH = {'Upwind': 1, 'ENO2': 2, 'WENO5': 3, 'WENO5Z': 3}
_SLAB_POINTS = 1 << 18             # points per slab of the eager curvature and advection terms


def _advection_padded(P, us, hs, nd: int, lead: int, scheme: str, eps: float = 1.0e-6):
    """
    Upwind approximation of `u . grad f` from a field padded by the ghost width of
    `scheme` ('Upwind', 'ENO2', 'WENO5' or 'WENO5Z'), written for torch.compile.

    Along each axis the one sided derivative on the upwind side is written as a
    central part minus `|u|` times a correction (the numerical dissipation), so
    that the backward and forward derivatives share their differences and only
    the correction depends on the sign of `u`. With first differences
    `d[j] = (f[j+1] - f[j])/h` and second differences `e[j] = d[j+1] - d[j]`,
    the correction is `e[i-1]/2` for 'Upwind', `(e[i-1] - minmod(e[i-1], e[i-1-s]))/2`
    with the smaller magnitude taken for 'ENO2' (Osher and Shu 1991), and the
    WENO correction of Jiang and Peng (2000) for 'WENO5', where `s` is the sign
    of `u`. 'WENO5Z' uses the same correction with the weights of Borges et al.
    (2008), `alpha_k = d_k (1 + tau / (eps + IS_k))` with `tau = |IS_0 - IS_2|`.
    """
    w = _ADVECTION_WIDTH[scheme]
    n = [P.shape[lead + b] - 2 * w for b in range(nd)]
    total = None
    for a in range(nd):
        ax = lead + a
        core = [slice(None)] * lead + [slice(w, w + n[b]) if b != a else slice(None) for b in range(nd)]
        F = P[tuple(core)]
        m = n[a] + 2 * w
        d = (F.narrow(ax, 1, m - 1) - F.narrow(ax, 0, m - 1)) / hs[a]
        e = d.narrow(ax, 1, m - 2) - d.narrow(ax, 0, m - 2)
        u = us[a]
        au = torch.abs(u)
        pos = u > 0
        if scheme in ('WENO5', 'WENO5Z'):
            def sd(k):
                return d.narrow(ax, k, n[a])

            def se(k):
                return e.narrow(ax, k, n[a])
            central = ((sd(2) + sd(3)) * 7.0 - (sd(1) + sd(4))) / 12.0
            # Arguments of the WENO correction, mirrored for u < 0
            pa = torch.where(pos, se(0), se(4))
            pb = torch.where(pos, se(1), se(3))
            pc = se(2)
            pd = torch.where(pos, se(3), se(1))
            is0 = 13.0 * (pa - pb) ** 2 + 3.0 * (pa - 3.0 * pb) ** 2
            is1 = 13.0 * (pb - pc) ** 2 + 3.0 * (pb + pc) ** 2
            is2 = 13.0 * (pc - pd) ** 2 + 3.0 * (3.0 * pc - pd) ** 2
            if scheme == 'WENO5Z':
                tau = torch.abs(is0 - is2)
                a0 = 1.0 + tau / (eps + is0)
                a1 = 6.0 * (1.0 + tau / (eps + is1))
                a2 = 3.0 * (1.0 + tau / (eps + is2))
            else:
                a0 = 1.0 / (eps + is0) ** 2
                a1 = 6.0 / (eps + is1) ** 2
                a2 = 3.0 / (eps + is2) ** 2
            asum = a0 + a1 + a2
            corr = (a0 / asum) * (pa - 2.0 * pb + pc) / 3.0 + ((a2 / asum) - 0.5) * (pb - 2.0 * pc + pd) / 6.0
        else:
            k = w - 1                                 # start of d[i-1] and of e[i-1]
            central = (d.narrow(ax, k, n[a]) + d.narrow(ax, k + 1, n[a])) * 0.5
            e0 = e.narrow(ax, k, n[a])
            if scheme == 'Upwind':
                corr = 0.5 * e0
            else:
                far = torch.where(pos, e.narrow(ax, k - 1, n[a]), e.narrow(ax, k + 1, n[a]))
                corr = 0.5 * (e0 - torch.where(torch.abs(e0) <= torch.abs(far), e0, far))
        t = u * central - au * corr
        total = t if total is None else total + t
    return total


def _advection_axis_eager(F, u, ax: int, n: int, h: float, scheme: str, out, positive: Optional[bool] = None,
                          eps: float = 1.0e-6) -> None:
    """
    Add the upwind `u_a df/dx_a` along the spatial dimension `ax` of `F` to `out`,
    with in place operations to keep the temporary memory low. `F` is padded by the
    ghost width of `scheme` along `ax` only, and `n` is the length of `out` along `ax`.
    The operations are those of `_advection_padded()`. For a constant velocity
    component, `positive` gives its sign, so that no value is read from the device.
    """
    w = _ADVECTION_WIDTH[scheme]
    m = n + 2 * w
    d = F.narrow(ax, 1, m - 1) - F.narrow(ax, 0, m - 1)
    d.div_(h)
    e = d.narrow(ax, 1, m - 2) - d.narrow(ax, 0, m - 2)
    scalar = positive is not None
    au = u.abs()
    pos = positive if scalar else u > 0
    if scheme in ('WENO5', 'WENO5Z'):
        central = d.narrow(ax, 2, n) + d.narrow(ax, 3, n)
        central.mul_(7.0).sub_(d.narrow(ax, 1, n)).sub_(d.narrow(ax, 4, n)).div_(12.0)
        out.addcmul_(u, central)
        del central, d

        def se(k):
            return e.narrow(ax, k, n)
        if scalar:
            pa, pb, pd = (se(0), se(1), se(3)) if pos else (se(4), se(3), se(1))
        else:
            pa = torch.where(pos, se(0), se(4))
            pb = torch.where(pos, se(1), se(3))
            pd = torch.where(pos, se(3), se(1))
        pc = se(2)
        t = pa - pb
        s0 = t.square().mul_(13.0)
        t.sub_(pb, alpha=2.0)                           # pa - 3 pb
        s0.addcmul_(t, t, value=3.0)
        torch.sub(pb, pc, out=t)
        s1 = t.square().mul_(13.0)
        torch.add(pb, pc, out=t)
        s1.addcmul_(t, t, value=3.0)
        torch.sub(pc, pd, out=t)
        s2 = t.square().mul_(13.0)
        torch.mul(pc, 3.0, out=t).sub_(pd)
        s2.addcmul_(t, t, value=3.0)
        if scheme == 'WENO5Z':
            torch.sub(s0, s2, out=t).abs_()             # tau
            s0.add_(eps).reciprocal_().mul_(t).add_(1.0)                  # alpha_0
            s1.add_(eps).reciprocal_().mul_(t).add_(1.0).mul_(6.0)        # alpha_1
            s2.add_(eps).reciprocal_().mul_(t).add_(1.0).mul_(3.0)        # alpha_2
        else:
            s0.add_(eps).square_().reciprocal_()            # alpha_0
            s1.add_(eps).square_().reciprocal_().mul_(6.0)  # alpha_1
            s2.add_(eps).square_().reciprocal_().mul_(3.0)  # alpha_2
        s1.add_(s0).add_(s2)                            # sum of the alphas
        s0.div_(s1)                                     # omega_0
        s2.div_(s1).sub_(0.5)                           # omega_2 - 1/2
        del s1
        torch.add(pa, pc, out=t).sub_(pb, alpha=2.0)
        s0.mul_(t).div_(3.0)
        torch.add(pb, pd, out=t).sub_(pc, alpha=2.0)
        s0.addcmul_(s2, t, value=1.0 / 6.0)            # the WENO correction
        out.addcmul_(au, s0, value=-1.0)
        return
    k = w - 1                                           # start of d[i-1] and of e[i-1]
    central = d.narrow(ax, k, n) + d.narrow(ax, k + 1, n)
    out.addcmul_(u, central, value=0.5)
    del central, d
    e0 = e.narrow(ax, k, n)
    if scheme == 'Upwind':
        out.addcmul_(au, e0, value=-0.5)
        return
    if scalar:
        far = e.narrow(ax, k - 1, n) if pos else e.narrow(ax, k + 1, n)
    else:
        far = torch.where(pos, e.narrow(ax, k - 1, n), e.narrow(ax, k + 1, n))
    corr = torch.where(e0.abs() <= far.abs(), e0, far)
    corr.neg_().add_(e0)                                # e0 - minmod
    out.addcmul_(au, corr, value=-0.5)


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
        self._device_type             = str(config['device_type']).upper()
        self._set_num_threads         = config['torch_threads']
        self._set_num_interop_threads = config['torch_threads_interop']
        self._verbose                 = config['verbose']

        if self._dtype_gpu not in (torch.float32, torch.float64):
            raise ValueError("dtype_gpu must be torch.float32 or torch.float64")

        # Set computing environment (CPU/GPU)
        # ===================================
        n_gpu = torch.cuda.device_count()
        if self._device_type == 'GPU':
            if n_gpu == 0:
                raise ValueError(f'No GPU available, but GPU requested: device_number={self._device_number}')
            self._device = torch.device(f'cuda:{self._device_number}')
            torch.cuda.set_device(self._device_number)
            if self._verbose:
                props = torch.cuda.get_device_properties(self._device_number)
                print(f'GPU {self._device_number}: {props.name}, {round(props.total_memory/1024**3, 2)} GB')
            torch.cuda.empty_cache()
        elif self._device_type == 'CPU':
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
            raise ValueError(f"device_type must be 'CPU' or 'GPU', got '{config['device_type']}'")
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
        # Always a copy, so that in place updates never change the caller's array
        if isinstance(array, torch.Tensor):
            return array.to(device=self._device, dtype=self._dtype_gpu, memory_format=torch.contiguous_format, copy=True)
        return torch.tensor(np.asarray(array), dtype=self._dtype_gpu, device=self._device)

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
        host = tensor.detach().cpu()
        if host.data_ptr() == tensor.data_ptr():
            host = host.clone()                              # never a view of the fields on a CPU
        return host.numpy().astype(self._dtype_cpu, copy=False)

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

    def _fill_ghosts(self, buf: torch.Tensor, lead: int, width: int) -> None:
        """
        Fill the `width` ghost layers on each side of a padded field from its interior.

        The spatial axes of `buf` are the last `ndim` dimensions, each padded by
        `width` cells on both sides. Periodic axes wrap around, and other axes
        use the even reflection of `get_shifted()`. The axes are filled one
        after the other, so the corner ghost cells hold the values of shifts
        along two axes.
        """
        w = width
        for a in range(self._ndim):
            d = lead + a
            m = buf.shape[d] - 2 * w
            if self._bc[a] == 'PERIODIC':
                buf.narrow(d, 0, w).copy_(buf.narrow(d, m, w))
                buf.narrow(d, m + w, w).copy_(buf.narrow(d, w, w))
            else:
                for g in range(w):
                    buf.narrow(d, g, 1).copy_(buf.narrow(d, 2 * w - 1 - g, 1))
                    buf.narrow(d, m + w + g, 1).copy_(buf.narrow(d, m + w - 1 - g, 1))

# =====================================================================================

    def _get_padded(self, f: torch.Tensor, width: int = 1) -> torch.Tensor:
        """
        Copy of a field with `width` ghost layers on each side of every spatial axis.

        Shifts of up to `width` cells along any combination of axes are then
        views of the padded field (see `_get_padded_view()`).
        """
        lead = f.dim() - self._ndim
        buf = f.new_empty(list(f.shape[:lead]) + [n + 2 * width for n in f.shape[lead:]])
        buf[tuple([slice(None)] * lead + [slice(width, width + n) for n in f.shape[lead:]])].copy_(f)
        self._fill_ghosts(buf, lead, width)
        return buf

# =====================================================================================

    def _get_padded_view(self, buf: torch.Tensor, width: int, shift: Sequence[int]) -> torch.Tensor:
        """
        View of a padded field shifted by `shift[a]` cells along each spatial axis,
        so that `view[..., i, j] = f[..., i + shift[0], j + shift[1]]`.
        """
        lead = buf.dim() - self._ndim
        sl = [slice(None)] * lead
        for a, s in enumerate(shift):
            n = buf.shape[lead + a] - 2 * width
            sl.append(slice(width + s, width + s + n))
        return buf[tuple(sl)]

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

    def get_advection_term(self, f: torch.Tensor, velocity: Sequence[Union[float, torch.Tensor]],
                           scheme: str = 'WENO5Z') -> torch.Tensor:
        """
        Upwind approximation of `u . grad f` for the advection equation `f_t + u . grad f = 0`.

        Along each axis the one sided difference on the upwind side of the local
        velocity component is used (Osher and Fedkiw 2003, Chapter 3), of first
        order ('Upwind'), second order ENO ('ENO2', Osher and Shu 1991) or fifth
        order WENO ('WENO5', Jiang and Peng 2000, or 'WENO5Z' with the weights of
        Borges et al. 2008). The ghost cells follow the boundary conditions
        (periodic wrap or even reflection).

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.
        velocity : sequence of float or torch.Tensor
            One velocity component per axis, each a number or a tensor
            broadcastable to `ndiv`.
        scheme : str, optional
            'Upwind', 'ENO2', 'WENO5' or 'WENO5Z' (default).

        Returns
        -------
        term : torch.Tensor
            Approximation of `u . grad f`, with the shape of `f`.
        """
        global _COMPILED_ADVECTION
        nd = self._ndim
        lead = f.dim() - nd
        w = _ADVECTION_WIDTH[scheme]
        us = [u if isinstance(u, torch.Tensor) else torch.tensor(float(u), dtype=f.dtype, device=f.device)
              for u in velocity]
        signs = [None if isinstance(u, torch.Tensor) else float(u) > 0.0 for u in velocity]
        hs = [float(h) for h in self._ddiv]
        P = self._get_padded(f, w)
        if getattr(self, '_use_compile', False):
            if _COMPILED_ADVECTION is None:
                _COMPILED_ADVECTION = _compile(_advection_padded)
            return _COMPILED_ADVECTION(P, us, hs, nd, lead, scheme)
        # Eager: one axis at a time, in slabs along another axis, so that the
        # temporaries stay at a few slab sizes
        out = torch.zeros_like(f)
        n = [int(x) for x in f.shape[lead:]]
        lead_size = int(np.prod(f.shape[:lead])) if lead else 1
        for a in range(nd):
            b = 0 if a != 0 else (1 if nd > 1 else 0)
            per_slice = lead_size * int(np.prod(n)) // n[b]
            chunk = n[b] if b == a else max(1, min(n[b], _SLAB_POINTS // max(1, per_slice)))
            core = [slice(None)] * lead + [slice(w, w + n[c]) if c != a else slice(None) for c in range(nd)]
            Fa = P[tuple(core)]
            u = us[a]
            for i0 in range(0, n[b], chunk):
                length = min(chunk, n[b] - i0)
                if b == a:
                    Fc, oc, uc = Fa, out, u
                else:
                    Fc = Fa.narrow(lead + b, i0, length)
                    oc = out.narrow(lead + b, i0, length)
                    uc = u.narrow(u.dim() - nd + b, i0, length) if u.dim() and u.shape[u.dim() - nd + b] > 1 else u
                _advection_axis_eager(Fc, uc, lead + a, n[a], hs[a], scheme, oc, signs[a])
        return out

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
        # Neighbor values are views of one padded copy of f, and the terms are accumulated in place
        nd = self._ndim
        h = [float(v) for v in self._ddiv]
        P = self._get_padded(f, 1)
        if getattr(self, '_use_compile', False):
            global _COMPILED_CURVATURE
            if _COMPILED_CURVATURE is None:
                _COMPILED_CURVATURE = _compile(_curvature_flow_padded)
            return _COMPILED_CURVATURE(P, tuple(h), nd, f.dim() - nd, float(eps))

        def body(P):
            def at(*pairs):
                shift = [0] * nd
                for a, s in pairs:
                    shift[a] += s
                return self._get_padded_view(P, 1, shift)
            grad = []
            for a in range(nd):
                grad.append((at((a, 1)) - at((a, -1))).div_(2.0 * h[a]))
            grad2 = grad[0] * grad[0]
            for g in grad[1:]:
                grad2.add_(g * g)
            c = at()
            num = None
            for a in range(nd):
                faa = (at((a, 1)) + at((a, -1))).sub_(2.0 * c).div_(h[a] ** 2)
                t = (grad2 - grad[a] * grad[a]).mul_(faa)
                del faa
                num = t if num is None else num.add_(t)
                for b in range(a + 1, nd):
                    fab = (at((a, 1), (b, 1)) - at((a, 1), (b, -1))).sub_(at((a, -1), (b, 1))).add_(at((a, -1), (b, -1)))
                    fab.div_(4.0 * h[a] * h[b])
                    num.sub_((2.0 * grad[a]).mul_(grad[b]).mul_(fab))
                    del fab
            del grad
            return num.div_(grad2.clamp_(min=eps))

        # Slabs along the first spatial axis keep the temporaries small for large fields
        lead = f.dim() - nd
        n0 = int(f.shape[lead])
        chunk = max(1, min(n0, _SLAB_POINTS // max(1, f.numel() // n0)))
        if chunk >= n0:
            return body(P)
        out = torch.empty_like(f)
        for i0 in range(0, n0, chunk):
            length = min(chunk, n0 - i0)
            out.narrow(lead, i0, length).copy_(body(P.narrow(lead, i0, length + 2)))
        return out

# =====================================================================================

    def get_stiffness_flow_term(self, f: torch.Tensor, stiffness: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
        """
        Evaluate `Gamma : (P H P)`, the weighted curvature flow term with a stiffness tensor.

        `H` is the Hessian of `f`, `P = I - n n` the projection onto the tangent
        plane of its level sets, with `n = grad f/|grad f|`, and `Gamma` a
        symmetric tensor field, the interface stiffness. The term is evaluated
        as `Gamma : H - 2 (Gamma n).(H n) + (n.Gamma n)(n.H n)` with central
        differences. With `Gamma = P` it equals `get_curvature_flow_term()`, and
        with `Gamma = s P` in 2D it is `s` times that term.

        Parameters
        ----------
        f : torch.Tensor
            Field with shape `(..., *ndiv)`.
        stiffness : torch.Tensor
            Tensor components with shape `(ndim (ndim + 1)/2, *ndiv)`, in the
            order xx, yy, xy in 2D and xx, yy, zz, xy, xz, yz in 3D.
        eps : float, optional
            Regularization of `|grad f|^2`.

        Returns
        -------
        term : torch.Tensor
            Weighted curvature flow term with the shape of `f`.
        """
        nd = self._ndim
        h = [float(v) for v in self._ddiv]
        pairs = [(a, a) for a in range(nd)] + [(a, b) for a in range(nd) for b in range(a + 1, nd)]
        P = self._get_padded(f, 1)

        def body(P, G):
            def at(*sh):
                shift = [0] * nd
                for a, s in sh:
                    shift[a] += s
                return self._get_padded_view(P, 1, shift)
            c = at()
            grad = [(at((a, 1)) - at((a, -1))).div_(2.0 * h[a]) for a in range(nd)]
            norm = grad[0] * grad[0]
            for g in grad[1:]:
                norm.add_(g * g)
            norm.clamp_(min=eps).sqrt_()
            n = [g.div_(norm) for g in grad]
            del norm
            hn = [torch.zeros_like(c) for _ in range(nd)]   # H n
            gn = [torch.zeros_like(c) for _ in range(nd)]   # Gamma n
            term = torch.zeros_like(c)
            for k, (a, b) in enumerate(pairs):
                if a == b:
                    hab = (at((a, 1)) + at((a, -1))).sub_(2.0 * c).div_(h[a] ** 2)
                else:
                    hab = (at((a, 1), (b, 1)) - at((a, 1), (b, -1))).sub_(at((a, -1), (b, 1))).add_(at((a, -1), (b, -1)))
                    hab.div_(4.0 * h[a] * h[b])
                gab = G[k]
                term.add_(hab * gab * (1.0 if a == b else 2.0))
                hn[a].add_(hab * n[b])
                gn[a].add_(gab * n[b])
                if a != b:
                    hn[b].add_(hab * n[a])
                    gn[b].add_(gab * n[a])
                del hab
            nhn = sum(hn[a] * n[a] for a in range(nd))
            ngn = sum(gn[a] * n[a] for a in range(nd))
            for a in range(nd):
                term.sub_(2.0 * gn[a] * hn[a])
            return term.add_(ngn * nhn)

        # Slabs along the first spatial axis keep the temporaries small for large fields
        lead = f.dim() - nd
        n0 = int(f.shape[lead])
        chunk = max(1, min(n0, _SLAB_POINTS // max(1, f.numel() // n0)))
        if chunk >= n0:
            return body(P, stiffness)
        out = torch.empty_like(f)
        for i0 in range(0, n0, chunk):
            length = min(chunk, n0 - i0)
            out.narrow(lead, i0, length).copy_(body(P.narrow(lead, i0, length + 2), stiffness.narrow(1, i0, length)))
        return out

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

    def get_boundary_frame_matrices(self, orientation_a, orientation_b, normal):
        """
        Orientations of two crystals in the frame of the boundary between them.

        Given orientation matrices `g` (lab to crystal, `v_crystal = g v_lab`)
        and a lab frame unit normal pointing from crystal a into crystal b,
        returns `P = T g_a^T` and `Q = T g_b^T`, where `T` rotates the lab frame
        so that the normal becomes the x axis. `P` and `Q` are crystal to
        boundary frame matrices, and the first row of `P` is the normal in the
        frame of crystal a. This is the input of grain boundary energy models
        such as GB5DOF. Works with numpy arrays or torch tensors.

        Parameters
        ----------
        orientation_a, orientation_b : ndarray or torch.Tensor, shape (n, 3, 3)
            Orientation matrices of the two crystals.
        normal : ndarray or torch.Tensor, shape (n, 3)
            Unit normals pointing from crystal a into crystal b.

        Returns
        -------
        P, Q : ndarray or torch.Tensor, shape (n, 3, 3)
        """
        if isinstance(normal, torch.Tensor):
            xp_stack, xp_cross = torch.stack, torch.linalg.cross
            n = normal / torch.clamp(torch.linalg.norm(normal, dim=-1, keepdim=True), min=1.0e-300)
            # Helper axis least aligned with the normal
            k = torch.argmin(torch.abs(n), dim=-1)
            e = torch.nn.functional.one_hot(k, 3).to(n.dtype)
            t1 = xp_cross(n, e, dim=-1)
            t1 = t1 / torch.linalg.norm(t1, dim=-1, keepdim=True)
            t2 = xp_cross(n, t1, dim=-1)
            T = xp_stack([n, t1, t2], dim=-2)
            ga = torch.as_tensor(orientation_a, dtype=n.dtype, device=n.device)
            gb = torch.as_tensor(orientation_b, dtype=n.dtype, device=n.device)
            return torch.matmul(T, ga.transpose(-1, -2)), torch.matmul(T, gb.transpose(-1, -2))
        n = np.asarray(normal, dtype=float)
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1.0e-300)
        e = np.eye(3)[np.argmin(np.abs(n), axis=-1)]
        t1 = np.cross(n, e)
        t1 /= np.linalg.norm(t1, axis=-1, keepdims=True)
        t2 = np.cross(n, t1)
        T = np.stack([n, t1, t2], axis=-2)
        ga = np.asarray(orientation_a, dtype=float)
        gb = np.asarray(orientation_b, dtype=float)
        return np.matmul(T, np.swapaxes(ga, -1, -2)), np.matmul(T, np.swapaxes(gb, -1, -2))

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
                                 symmetry: Union[str, int] = 'cubic', convention: str = 'lab_to_crystal') -> np.ndarray:
        """
        Disorientation angle between pairs of crystal orientations.

        The disorientation is the misorientation with the smallest rotation
        angle among all symmetrically equivalent descriptions, taking the
        crystal symmetry of both grains and the switching symmetry (exchange of
        the two grains) into account. For the angle alone, the switching
        symmetry does not change the result.

        In 2D, orientations are angles (radians) and `symmetry` is the n-fold
        rotational symmetry of the crystal (an integer, for example 4 or 6,
        'cubic' for the 4-fold symmetry of a square lattice, or 'none'). In 3D,
        orientations are rotation matrices and `symmetry` is 'cubic' (the 24
        proper rotations of the cubic point group) or 'none'.

        Parameters
        ----------
        orientation_a, orientation_b : ndarray
            Shape (n,) of angles in 2D, or (n, 3, 3) of rotation matrices in 3D.
        symmetry : str or int, optional
            Crystal symmetry, see above.
        convention : str, optional
            Convention of 3D matrices, 'lab_to_crystal' (default, `v_crystal =
            g v_lab`, as stored by `set_domain_orientations()`) or
            'crystal_to_lab'. With the wrong convention the crystal symmetry is
            applied on the wrong side and the angles are wrong.

        Returns
        -------
        theta : ndarray, shape (n,)
            Disorientation angle in radians.
        """
        a = np.asarray(orientation_a, dtype=float)
        b = np.asarray(orientation_b, dtype=float)
        if a.ndim == 1:
            d = np.abs(a - b)
            sym = str(symmetry).lower()
            fold = 1 if sym == 'none' else 4 if sym == 'cubic' else int(symmetry)
            period = 2.0 * np.pi / fold
            d = np.mod(d, period)
            return np.minimum(d, period - d)
        traces, _, _ = self._get_misorientation_traces(a, b, symmetry, convention)
        cos_theta = np.clip((np.max(traces, axis=1) - 1.0) / 2.0, -1.0, 1.0)
        return np.arccos(cos_theta)

# =====================================================================================

    def get_disorientation(self, orientation_a: np.ndarray, orientation_b: np.ndarray,
                           symmetry: str = 'cubic', convention: str = 'lab_to_crystal') -> Tuple[np.ndarray, np.ndarray]:
        """
        Disorientation angle and axis between pairs of 3D crystal orientations.

        The angle is that of `get_misorientation_angle()`. The axis is given in
        crystal coordinates and, for cubic symmetry, in the fundamental zone
        with the switching symmetry, that is with components `u >= v >= w >= 0`
        (the standard stereographic triangle). The proper rotations of the cubic
        group permute the axis components with sign changes of determinant +1,
        and exchanging the two grains reverses the axis, which together allow
        any permutation and any signs.

        Parameters
        ----------
        orientation_a, orientation_b : ndarray, shape (n, 3, 3)
            Rotation matrices.
        symmetry : str, optional
            'cubic' or 'none'.
        convention : str, optional
            'lab_to_crystal' (default) or 'crystal_to_lab', see
            `get_misorientation_angle()`.

        Returns
        -------
        theta : ndarray, shape (n,)
            Disorientation angle in radians.
        axis : ndarray, shape (n, 3)
            Unit rotation axis in crystal coordinates. Zero where the angle is
            zero. With symmetry 'none' the axis is that of `g_a g_b^T`.
        """
        a = np.asarray(orientation_a, dtype=float)
        b = np.asarray(orientation_b, dtype=float)
        if a.ndim != 3:
            raise ValueError("get_disorientation() is for 3D rotation matrices")
        traces, delta, ops = self._get_misorientation_traces(a, b, symmetry, convention)
        best = np.argmax(traces, axis=1)
        m = np.matmul(ops[best], delta)                                # S delta with the smallest angle
        theta = np.arccos(np.clip((np.trace(m, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))
        axis = np.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], axis=1)
        # Near 180 degrees (only possible without symmetry) the axis follows from the symmetric part
        large = theta > np.pi - 1.0e-4
        if np.any(large):
            sym_part = (m[large] + np.swapaxes(m[large], 1, 2)) / 2.0 + np.eye(3)
            col = np.argmax(np.linalg.norm(sym_part, axis=1), axis=1)
            axis[large] = sym_part[np.arange(col.size), :, col]
        norm = np.linalg.norm(axis, axis=1, keepdims=True)
        axis = np.where(norm > 1.0e-12, axis / np.maximum(norm, 1.0e-300), 0.0)
        if str(symmetry).lower() == 'cubic':
            axis = -np.sort(-np.abs(axis), axis=1)
        return theta, axis

# =====================================================================================

    def _get_misorientation_traces(self, a: np.ndarray, b: np.ndarray, symmetry, convention):
        """
        Traces of `S g_a g_b^T` for all symmetry operators `S`, with `g` lab to crystal.
        """
        conv = str(convention).lower()
        if conv == 'crystal_to_lab':
            a, b = np.swapaxes(a, 1, 2), np.swapaxes(b, 1, 2)
        elif conv != 'lab_to_crystal':
            raise ValueError("convention must be 'lab_to_crystal' or 'crystal_to_lab'")
        sym = str(symmetry).lower()
        if sym not in ('cubic', 'none'):
            raise ValueError("symmetry must be 'cubic' or 'none' in 3D")
        delta = np.matmul(a, np.swapaxes(b, 1, 2))                   # g_a g_b^T, crystal b to crystal a
        ops = np.eye(3)[None] if sym == 'none' else self.get_cubic_symmetry_operators()
        # tr(S S1 delta S2^T) = tr(S2^T S S1 delta), so left multiplication covers all pairs of
        # operators, and the switched misorientation delta^T has the same traces
        traces = delta.reshape(len(delta), 9) @ np.swapaxes(ops, 1, 2).reshape(len(ops), 9).T
        return traces, delta, ops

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
