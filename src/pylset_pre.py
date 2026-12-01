# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import itertools
import numpy as np
import os
import torch
import time
from scipy import ndimage as ndi
from scipy import sparse
from scipy.spatial import cKDTree
from typing import Union, List, Dict, Any, Optional, Sequence, Tuple
from pylset_base import setup_base

SDF_METHODS = ('EDT', 'FMM', 'FSM', 'BRUTE')

class setup_pre(setup_base):

    def __init__(self, domain_size: np.ndarray, ndiv: np.ndarray, config: Dict[str, Any]) -> None:
        """
        Initialize the pre-processing class.

        Parameters
        ----------
        domain_size : ndarray of float, shape (ndim,)
            Physical size of the domain along each axis.
        ndiv : ndarray of int, shape (ndim,)
            Number of grid points along each axis.
        config : dict
            Configuration parameters as key-value pairs. See the
            [pyLSET overview](core.md) for the complete list.
        """

        # Initiate the inherited class
        # ============================
        super().__init__(domain_size, ndiv, config)

        # Handle input arguments
        # ======================
        self._sdf_method          = config['sdf_method']
        self._band_width          = config['band_width']
        self._use_coloring        = config['use_coloring']
        self._coloring_separation = config['coloring_separation']

        # Domain bookkeeping, set by do_sdf()
        # ===================================
        self._domain_ids    = None # Domain IDs (labels), one per domain
        self._domain_field  = None # Index of the level set field holding each domain
        self._domain_mobile = None # True for domains whose level set is evolved
        self._domain_map0   = None # Domain ID map at initialization

# =====================================================================================

    def set_sdf_method(self, method: str) -> None:
        """
        Set the default method used by `do_sdf()`.

        Parameters
        ----------
        method : str
            'EDT', 'FMM', 'FSM' or 'Brute'.
        """
        self._check_sdf_method(method)
        self._sdf_method = method

# =====================================================================================

    def get_sdf_method(self) -> str:
        """
        Get the default method used by `do_sdf()`.

        Returns
        -------
        method : str
            Current default method.
        """
        return self._sdf_method

# =====================================================================================

    def set_band_width(self, band_width: Optional[float]) -> None:
        """
        Set the half width of the band in which level sets are kept as signed distance functions.

        Outside the band, level set values are clamped to plus or minus the band
        half width. None disables clamping.

        Parameters
        ----------
        band_width : float or None
            Band half width in units of the largest grid spacing.
        """
        self._band_width = band_width

# =====================================================================================

    def get_band_width(self) -> Optional[float]:
        """
        Get the band half width in units of the largest grid spacing.

        Returns
        -------
        band_width : float or None
            Band half width, or None if clamping is disabled.
        """
        return self._band_width

# =====================================================================================

    def get_domain_ids(self) -> np.ndarray:
        """
        Get the IDs of the domains registered by `do_sdf()`.

        Returns
        -------
        domain_ids : ndarray of int
            One ID per domain.
        """
        return self._domain_ids

# =====================================================================================

    def get_domain_field(self) -> np.ndarray:
        """
        Get the index of the level set field that holds each domain.

        Without coloring this is `0, 1, 2, ...`. With coloring, several domains
        share one field.

        Returns
        -------
        domain_field : ndarray of int
            Field index for each domain, in the order of `get_domain_ids()`.
        """
        return self._domain_field

# =====================================================================================

    def _check_sdf_method(self, method: str) -> str:
        """
        Validate a distance method name and return it in upper case.
        """
        m = str(method).upper()
        if m not in SDF_METHODS:
            raise ValueError(f"Unknown method '{method}', valid choices are 'EDT', 'FMM', 'FSM' and 'Brute'")
        return m

# =====================================================================================

    def _get_band_distance(self, band_width: Optional[float] = None) -> Optional[float]:
        """
        Convert a band half width in grid spacings to a distance.
        """
        bw = self._band_width if band_width is None else band_width
        if bw is None:
            return None
        return float(bw) * float(np.max(self._ddiv))

# =====================================================================================

    def do_sphere_labels(self, radius: float, center: Optional[Sequence[float]] = None,
                         inside_id: int = 1, outside_id: int = 2) -> np.ndarray:
        """
        Generate a label array with a disk (2D) or sphere (3D) embedded in a matrix.

        Parameters
        ----------
        radius : float
            Radius of the disk or sphere.
        center : sequence of float, optional
            Center coordinates. Defaults to the center of the domain.
        inside_id : int, optional
            Label of the disk or sphere.
        outside_id : int, optional
            Label of the surrounding matrix.

        Returns
        -------
        labels : ndarray of int, shape ndiv
            Label array.
        """
        if center is None:
            center = 0.5 * self._domain_size
        coords = self.get_meshgrid()
        r2 = np.zeros(self._ndiv, dtype=float)
        for a in range(self._ndim):
            r2 += (coords[a] - center[a]) ** 2
        return np.where(r2 <= radius ** 2, inside_id, outside_id).astype(np.int32)

# =====================================================================================

    def do_voronoi_labels(self, n_grains: int, seed: Optional[int] = None) -> np.ndarray:
        """
        Generate a Voronoi polycrystal as a label array.

        Seed points are placed at random. Periodic axes are handled by periodic
        copies of the seeds, so grains wrap across periodic boundaries.

        Parameters
        ----------
        n_grains : int
            Number of grains.
        seed : int, optional
            Seed for the random number generator.

        Returns
        -------
        labels : ndarray of int, shape ndiv
            Grain IDs from 1 to `n_grains`.
        """
        rng = np.random.default_rng(seed)
        points = rng.random((n_grains, self._ndim)) * self._domain_size
        ids    = np.arange(1, n_grains + 1)

        # Periodic copies of the seed points
        shifts = [[0.0] for _ in range(self._ndim)]
        for a in range(self._ndim):
            if self._bc[a] == 'PERIODIC':
                shifts[a] = [-self._domain_size[a], 0.0, self._domain_size[a]]
        all_points = []
        all_ids    = []
        for shift in np.array(np.meshgrid(*shifts, indexing='ij')).reshape(self._ndim, -1).T:
            all_points.append(points + shift)
            all_ids.append(ids)
        tree = cKDTree(np.vstack(all_points))
        all_ids = np.concatenate(all_ids)

        coords = np.stack([c.ravel() for c in self.get_meshgrid()], axis=1)
        _, nearest = tree.query(coords)
        return all_ids[nearest].reshape(self._ndiv).astype(np.int32)

# =====================================================================================

    def get_label_adjacency(self, labels: np.ndarray) -> np.ndarray:
        """
        Find pairs of labels that touch, honoring the boundary conditions.

        Two labels touch if they occupy neighboring pixels or voxels, including
        diagonal neighbors (8 neighbors in 2D and 26 in 3D). Diagonal contacts
        are included because level set fields of domains touching at a corner
        interact, so such domains must not share a field.

        Parameters
        ----------
        labels : ndarray of int, shape ndiv
            Label array.

        Returns
        -------
        pairs : ndarray of int, shape (n_pairs, 2)
            Unique pairs `(a, b)` with `a < b` of labels that touch.
        """
        nd = self._ndim
        offsets = [np.array(o) - 1 for o in np.ndindex(*([3] * nd))]
        # Keep one offset of each pair +o and -o
        offsets = [o for o in offsets if any(o) and tuple(o) > tuple(-o)]
        span = int(labels.max()) + 3
        device = getattr(self, '_device', torch.device('cpu'))
        dtype = torch.int32 if span < 2 ** 31 else torch.int64
        # Labels shifted by 1 (so -1 maps to 0) with one ghost layer, wrapped on
        # periodic axes and set to -1 (a value no label has) elsewhere
        P = torch.as_tensor(np.asarray(labels), device=device).to(dtype) + 1
        for a in range(nd):
            if self._bc[a] == 'PERIODIC':
                lo, hi = P.narrow(a, P.shape[a] - 1, 1), P.narrow(a, 0, 1)
            else:
                shape = list(P.shape)
                shape[a] = 1
                lo = hi = torch.full(shape, -1, dtype=dtype, device=device)
            P = torch.cat([lo, P, hi], dim=a)
        core = P[tuple(slice(1, -1) for _ in range(nd))]
        pairs = []
        for o in offsets:
            nb = P[tuple(slice(1 + int(o[a]), P.shape[a] - 1 + int(o[a])) for a in range(nd))]
            diff = (core != nb) & (nb >= 0)
            a_, b_ = core[diff].to(torch.int64), nb[diff].to(torch.int64)
            if a_.numel():
                # Pairs as single integer keys
                pairs.append(torch.unique(torch.minimum(a_, b_) * span + torch.maximum(a_, b_)))
        if not pairs:
            return np.zeros((0, 2), dtype=np.int64)
        keys = torch.unique(torch.cat(pairs)).cpu().numpy()
        return np.stack([keys // span - 1, keys % span - 1], axis=1)

# =====================================================================================

    def _get_pairs_across_immobile(self, labels: np.ndarray, immobile_ids: np.ndarray, distance: float) -> np.ndarray:
        """
        Pairs of mobile labels that face each other across an immobile region.

        Every point of the immobile region gets the label of the nearest mobile
        point. Two labels form a pair where their parts of the immobile region
        meet at points within `distance` of both, as on the two sides of a thin
        immobile plate. Returns pairs `(a, b)` with `a < b`.
        """
        labels = np.asarray(labels)
        imm = np.isin(labels, immobile_ids)
        mob = (labels >= 0) & ~imm
        if not imm.any() or not mob.any():
            return np.zeros((0, 2), dtype=np.int64)
        dist, idx = ndi.distance_transform_edt(~mob, sampling=self._ddiv, return_indices=True)
        near = labels[tuple(idx)]
        close = imm & (dist <= distance)
        pairs = []
        for a in range(labels.ndim):
            sl0 = [slice(None)] * labels.ndim
            sl1 = [slice(None)] * labels.ndim
            sl0[a], sl1[a] = slice(0, -1), slice(1, None)
            sl0, sl1 = tuple(sl0), tuple(sl1)
            m = close[sl0] & close[sl1] & (near[sl0] != near[sl1])
            if m.any():
                x, y = near[sl0][m].astype(np.int64), near[sl1][m].astype(np.int64)
                pairs.append(np.unique(np.stack([np.minimum(x, y), np.maximum(x, y)], axis=1), axis=0))
        if not pairs:
            return np.zeros((0, 2), dtype=np.int64)
        return np.unique(np.vstack(pairs), axis=0)

# =====================================================================================

    def _get_conflict_graph(self, labels: np.ndarray, domain_ids: np.ndarray, immobile: np.ndarray,
                            separation: int):
        """
        Pairs of domains that may not share a level set field.

        Mobile domains conflict when their distance in the adjacency graph is
        at most `separation`, counted through mobile domains only, or when they
        face each other across an immobile region at less than about a band
        width. Paths through immobile domains are not counted, since every
        domain touching an immobile domain would otherwise conflict with all
        others touching it. Immobile domains conflict by their distance in the
        full adjacency graph. Returns a sparse matrix in list of lists format,
        indexed like `domain_ids`.
        """
        n = domain_ids.size
        pairs = self.get_label_adjacency(labels)
        pairs = pairs[np.isin(pairs[:, 0], domain_ids) & np.isin(pairs[:, 1], domain_ids)]

        def matrix(p):
            if p.shape[0] == 0:
                return sparse.csr_matrix((n, n), dtype=np.int32)
            r = np.searchsorted(domain_ids, p[:, 0])
            c = np.searchsorted(domain_ids, p[:, 1])
            m = sparse.coo_matrix((np.ones(r.size), (r, c)), shape=(n, n)).tocsr()
            return ((m + m.T) > 0).astype(np.int32)

        def within(adj):
            conflict = adj.copy()
            power = adj.copy()
            for _ in range(separation - 1):
                power = ((power @ adj) > 0).astype(np.int32)
                conflict = ((conflict + power) > 0).astype(np.int32)
            return conflict

        adj = matrix(pairs)
        if not immobile.any():
            conflict = within(adj)
        else:
            keep = sparse.diags((~immobile).astype(np.int32))
            adj_mobile = (keep @ adj @ keep).tocsr()
            band = self._get_band_distance() if hasattr(self, '_get_band_distance') else None
            if band is None:
                band = 6.0 * float(np.max(self._ddiv))
            across = self._get_pairs_across_immobile(labels, domain_ids[immobile], band + float(np.max(self._ddiv)))
            across = across[np.isin(across[:, 0], domain_ids) & np.isin(across[:, 1], domain_ids)]
            adj_mobile = ((adj_mobile + matrix(across)) > 0).astype(np.int32)
            pick = sparse.diags(immobile.astype(np.int32))
            conflict = within(adj_mobile) + pick @ within(adj) @ pick
            conflict = (conflict > 0).astype(np.int32)
        conflict = sparse.csr_matrix(conflict)
        conflict.setdiag(0)
        conflict.eliminate_zeros()
        return conflict.tolil()

# =====================================================================================

    def do_coloring(self, labels: np.ndarray, separation: Optional[int] = None,
                    immobile_ids: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Assign domains to a small number of level set fields by graph coloring.

        Two domains may share a field only if their distance in the adjacency
        graph exceeds `separation`. With `separation = 1` neighbors get different
        fields, with `separation = 2` also neighbors of neighbors do, and so on.
        For mobile domains the distance is counted through mobile domains only,
        and mobile domains that face each other across an immobile region at
        less than about a band width count as neighbors. Mobile and immobile
        domains are colored separately so that they never share a field. Greedy
        coloring in order of decreasing degree is used.

        Parameters
        ----------
        labels : ndarray of int, shape ndiv
            Label array.
        separation : int, optional
            Minimum graph distance between domains sharing a field minus one.
            Defaults to the configuration value `coloring_separation`.
        immobile_ids : sequence of int, optional
            IDs of immobile domains.

        Returns
        -------
        domain_ids : ndarray of int
            Sorted domain IDs.
        domain_field : ndarray of int
            Field index for each domain. Fields of mobile domains come first.

        Notes
        -----
        During the evolution, topological changes can bring two domains of the
        same field close to each other, and they would merge if they came into
        contact. `do_recoloring()` detects such pairs and moves one of the two
        domains to another field. Call it at regular intervals. A larger
        `separation` detects the pairs earlier.
        """
        if separation is None:
            separation = self._coloring_separation
        separation = max(int(separation), 1)
        domain_ids = np.unique(labels)
        n = domain_ids.size
        index_of = {d: i for i, d in enumerate(domain_ids)}
        immobile = np.zeros(n, dtype=bool)
        if immobile_ids is not None:
            for d in immobile_ids:
                if d in index_of:
                    immobile[index_of[d]] = True

        conflict = self._get_conflict_graph(labels, domain_ids, immobile, separation)

        # Greedy coloring, mobile and immobile domains separately
        domain_field = np.full(n, -1, dtype=np.int64)
        n_fields = 0
        for group in (np.flatnonzero(~immobile), np.flatnonzero(immobile)):
            if group.size == 0:
                continue
            degree = np.array([len(conflict.rows[i]) for i in group])
            order = group[np.argsort(-degree, kind='stable')]
            local = {}
            for i in order:
                used = {local[j] for j in conflict.rows[i] if j in local}
                c = 0
                while c in used:
                    c += 1
                local[i] = c
            for i, c in local.items():
                domain_field[i] = n_fields + c
            n_fields += max(local.values()) + 1
        return domain_ids, domain_field

# =====================================================================================

    def _register_domains(self, labels: np.ndarray, immobile_ids: Optional[Sequence[int]],
                          use_coloring: bool) -> None:
        """
        Register domain IDs, field assignment and mobile flags for a label array.
        """
        if use_coloring:
            domain_ids, domain_field = self.do_coloring(labels, immobile_ids=immobile_ids)
        else:
            domain_ids   = np.unique(labels)
            domain_field = np.arange(domain_ids.size)
        mobile = np.ones(domain_ids.size, dtype=bool)
        if immobile_ids is not None:
            mobile[np.isin(domain_ids, np.asarray(immobile_ids))] = False
        self._domain_ids    = domain_ids
        self._domain_field  = domain_field
        self._domain_mobile = mobile
        self._domain_map0   = np.asarray(labels).copy()

# =====================================================================================

    def do_sdf(self, labels: np.ndarray, method: Optional[str] = None, band_width: Optional[float] = None,
               immobile_ids: Optional[Sequence[int]] = None, use_coloring: Optional[bool] = None,
               pinned_labels: Optional[np.ndarray] = None,
               exact_sdf: Optional[Dict[int, np.ndarray]] = None) -> np.ndarray:
        """
        Generate signed distance fields from a pixel (2D) or voxel (3D) label array.

        Each distinct value in `labels` defines one domain (grain, particle or
        other region). The returned fields are positive inside, zero on and
        negative outside the domain boundary. Values are taken at pixel or voxel
        centers and boundaries lie on the faces between pixels or voxels with
        different labels, so a voxel next to a boundary gets the value `+h/2` or
        `-h/2` for a boundary normal to a grid axis.

        Calling this function also registers the domains (IDs, field assignment
        and mobile flags) in the simulation object.

        Parameters
        ----------
        labels : ndarray of int, shape ndiv
            Domain ID of each pixel or voxel, for example a grain map from
            diffraction contrast tomography.
        method : str, optional
            'EDT' (exact Euclidean distance transform), 'FMM' (fast marching,
            requires scikit-fmm), 'FSM' (fast sweeping) or 'Brute' (exact distance
            to the extracted boundary, 2D only so far). Defaults to the
            configuration value `sdf_method`.
        band_width : float, optional
            Half width, in units of the largest grid spacing, beyond which values
            are clamped. Defaults to the configuration value `band_width`.
        immobile_ids : sequence of int, optional
            IDs of domains whose level sets are immobile, for example free
            surfaces, particles or inclusions.
        use_coloring : bool, optional
            Group domains that are not neighbors in shared fields
            (`do_coloring()`). Defaults to the configuration value `use_coloring`.
        pinned_labels : ndarray of int, shape ndiv, optional
            Continuation of the mobile domains into the immobile domains, for the
            'Pinned' contact condition. Inside immobile domains, the mobile level
            sets are computed from these labels instead of `labels`, so that
            interfaces between mobile domains continue into the immobile domains
            and stay fixed where they meet them. Values outside immobile domains
            are not used.
        exact_sdf : dict of int to ndarray, optional
            Signed distance fields of shape ndiv, positive inside, for some of
            the domains, for example from `do_surface_sdf()` or from an analytic
            expression. They are used in place of the distance computed from the
            labels, which puts the boundary on the cell faces. This matters
            mainly for immobile domains with a condition of a scalar field on
            their surface. The labels still register the domains and should agree
            with the sign of each field, for example
            `labels = np.where(sdf > 0, domain_id, labels)`. A warning is printed
            where they differ farther than one grid spacing from the surface.

        Returns
        -------
        phi : ndarray of float, shape (n_fields, *ndiv)
            Signed distance fields, one per field.

        Raises
        ------
        ValueError
            If the shape of `labels` does not match the grid, or if `exact_sdf`
            holds a domain that is not in `labels` or a field of the wrong shape.
        """
        if self._verbose:
            tstart = time.time()
        labels = np.asarray(labels)
        if tuple(labels.shape) != tuple(self._ndiv):
            raise ValueError(f"labels must have shape {tuple(self._ndiv)}, got {labels.shape}")
        exact = {} if exact_sdf is None else {int(d): np.asarray(f, dtype=float) for d, f in exact_sdf.items()}
        if exact:
            present = np.unique(labels)
            h_max = float(np.max(self._ddiv))
            for d, f in exact.items():
                if d not in present:
                    raise ValueError(f"exact_sdf holds domain {d}, which is not in labels")
                if tuple(f.shape) != tuple(self._ndiv):
                    raise ValueError(f"exact_sdf of domain {d} must have shape {tuple(self._ndiv)}, got {f.shape}")
                n_diff = int(np.count_nonzero(((f > h_max) & (labels != d)) | ((f < -h_max) & (labels == d))))
                if n_diff:
                    print(f"Warning: the labels of domain {d} differ from the sign of its exact_sdf at {n_diff} "
                          "points farther than one grid spacing from its surface")
        method = self._check_sdf_method(self._sdf_method if method is None else method)
        if use_coloring is None:
            use_coloring = self._use_coloring
        band = self._get_band_distance(band_width)

        self._register_domains(labels, immobile_ids, use_coloring)
        n_fields = int(self._domain_field.max()) + 1
        labels_mobile = labels
        if pinned_labels is not None:
            pinned_labels = np.asarray(pinned_labels)
            if tuple(pinned_labels.shape) != tuple(self._ndiv):
                raise ValueError(f"pinned_labels must have shape {tuple(self._ndiv)}, got {pinned_labels.shape}")
            in_immobile = np.isin(labels, self._domain_ids[~self._domain_mobile])
            labels_mobile = np.where(in_immobile, pinned_labels, labels)
        phi = np.empty((n_fields, *self._ndiv), dtype=self._dtype_cpu)

        def build(k):
            ids_k = self._domain_ids[self._domain_field == k]
            mobile_k = bool(self._domain_mobile[self._domain_field == k].any())
            ids_exact = [int(d) for d in ids_k if int(d) in exact]
            ids_rest  = [d for d in ids_k if int(d) not in exact]
            if ids_rest:
                mask = np.isin(labels_mobile if mobile_k else labels, ids_rest)
                if method == 'EDT':
                    phi[k] = self._get_sdf_edt(mask, band)
                else:
                    phi0 = np.where(mask, 0.5, -0.5)
                    phi[k] = self.get_sdf_from_field(phi0, method=method, band=band)
            else:
                phi[k] = -np.inf
            # Domains sharing a field are apart, so the field is the largest of their distances
            for d in ids_exact:
                np.maximum(phi[k], exact[d], out=phi[k])
            if ids_exact and band is not None:
                np.clip(phi[k], -band, band, out=phi[k])
        if method == 'EDT' and n_fields > 1:
            # The distance transforms release the GIL, so the fields are built in parallel threads
            from concurrent.futures import ThreadPoolExecutor
            # Each worker holds about 36 bytes per padded grid point, and the workers may use a
            # quarter of the physical memory
            pads = self._get_pad_width(band)
            per_worker = 36.0 * float(np.prod([n + p[0] + p[1] for n, p in zip(self._ndiv, pads)]))
            try:
                budget = 0.25 * os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
            except (AttributeError, ValueError, OSError):
                budget = 4.0 * per_worker
            workers = max(1, min(int(self._set_num_threads or 1), n_fields, int(budget // per_worker)))
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(build, range(n_fields)))
        else:
            for k in range(n_fields):
                build(k)

        if self._verbose:
            print(f'Time to generate {n_fields} signed distance fields ({method}): {time.time() - tstart:.3f} s')
        return phi

# =====================================================================================

    def get_sdf_from_field(self, phi0: Union[np.ndarray, torch.Tensor], method: str = 'FSM',
                           band: Optional[float] = None) -> np.ndarray:
        """
        Compute the signed distance function to the zero contour of a field.

        The zero contour is located by linear interpolation between neighboring
        grid points, so subgrid information in `phi0` is kept. This function is
        used both for initialization and for reinitialization.

        Parameters
        ----------
        phi0 : ndarray or torch.Tensor, shape ndiv
            Field whose zero contour defines the interface. Positive inside.
        method : str, optional
            'FMM', 'FSM' or 'Brute'.
        band : float, optional
            Distance beyond which values are clamped. None gives full fields.

        Returns
        -------
        phi : ndarray of float, shape ndiv
            Signed distance function.
        """
        method = self._check_sdf_method(method)
        if isinstance(phi0, torch.Tensor):
            phi0 = phi0.detach().cpu().numpy()
        phi0 = np.asarray(phi0, dtype=float)
        if method == 'FMM':
            phi = self._get_sdf_fmm(phi0, band)
        elif method == 'FSM':
            phi = self.to_host(self._get_sdf_fsm(self.to_device(phi0)))
        elif method == 'BRUTE':
            phi = self._get_sdf_brute(phi0, band)
        else:
            raise ValueError("The 'EDT' method needs a binary mask and is only available in do_sdf()")
        if band is not None:
            np.clip(phi, -band, band, out=phi)
        return phi.astype(self._dtype_cpu, copy=False)

# =====================================================================================

    def do_surface_sdf(self, vertices: np.ndarray, cells: np.ndarray,
                       band_width: Optional[float] = None) -> np.ndarray:
        """
        Signed distance on the grid to a closed surface given as a mesh.

        The surface is made of line segments in 2D or triangles in 3D, for
        example read by `load_surface()`. Within the band, the value at each grid
        point is the exact distance to the nearest segment or triangle. Outside
        the band it is plus or minus the band half width. The value is positive
        inside the surface. The inside is found by counting the crossings of the
        surface along the grid lines in each axis direction, so the orientation of
        the cells does not matter, and the result is the majority over the axes.
        A grid line that crosses the surface an odd number of times gives no
        result, and a point is outside when no axis gives a result. A surface
        that is not closed gives a warning. Small holes are thereby bridged by
        the other axes, while the inside of a surface with a large opening is not
        defined. Nested closed surfaces enclose the region between them, as in
        the even-odd rule. Repeated cells are removed with a warning, since they
        would cancel in the count.

        The result can be given to `do_sdf()` through `exact_sdf`, for example for
        an immobile domain with a condition of a scalar field on its surface.
        Periodic axes wrap the surface around, so it may extend beyond the
        domain along them. Along other axes, parts of the surface outside the
        domain still count for the inside.

        Parameters
        ----------
        vertices : ndarray of float, shape (n_vertices, ndim)
            Vertex coordinates, in the coordinates of the grid where the cell
            centers lie at `(i + 1/2)*ddiv`.
        cells : ndarray of int, shape (n_cells, ndim)
            Vertex indices of the segments (2D) or triangles (3D).
        band_width : float, optional
            Half width, in units of the largest grid spacing, of the band in which
            the distance is computed. Defaults to the configuration value
            `band_width`.

        Returns
        -------
        phi : ndarray of float, shape ndiv
            Signed distance to the surface, positive inside.

        Raises
        ------
        ValueError
            If the arrays have the wrong shape or no band width is set.
        """
        if self._verbose:
            tstart = time.time()
        band = self._get_band_distance(band_width)
        if band is None:
            raise ValueError("do_surface_sdf() needs a band width, since the distance is computed within the band")
        nd = self._ndim
        V = np.asarray(vertices, dtype=float)
        C = np.asarray(cells, dtype=np.int64)
        if V.ndim != 2 or V.shape[1] != nd:
            raise ValueError(f"vertices must have shape (n_vertices, {nd}), got {V.shape}")
        if C.ndim != 2 or C.shape[1] != nd:
            kind = 'segments' if nd == 2 else 'triangles'
            raise ValueError(f"cells must have shape (n_cells, {nd}) for {kind} in {nd}D, got {C.shape}")
        if C.shape[0] == 0:
            raise ValueError("The surface has no cells")
        if C.min() < 0 or C.max() >= V.shape[0]:
            raise ValueError("cells refer to vertices that do not exist")
        # A cell given twice would be crossed twice by the grid lines and cancel itself in the count,
        # so repeated cells are removed, also when their vertices are repeated rather than shared
        _, vid = np.unique(V, axis=0, return_inverse=True)
        _, first = np.unique(np.sort(vid.reshape(-1)[C], axis=1), axis=0, return_index=True)
        if first.size < C.shape[0]:
            print(f"Warning: {C.shape[0] - first.size} repeated surface cells were removed.")
            C = C[np.sort(first)]
        P = self._split_surface_cells(V[C], float(np.min(self._ddiv)))
        P = torch.as_tensor(P, dtype=torch.float64, device=self._device)
        d = torch.sqrt(self._get_surface_distance2(P, band)).clamp_max(band)
        inside, disagree, n_odd = self._get_surface_inside(P)
        # Points on the surface may fall on either side, which does not matter at distance zero
        n_disagree = int((disagree.reshape(-1) & (d > 1.0e-6 * float(np.min(self._ddiv)))).sum())
        if n_odd or n_disagree:
            print(f"Warning: the surface does not seem to be closed. {n_odd} grid lines cross it an odd number "
                  f"of times, and the axis directions disagree on the inside at {n_disagree} grid points.")
        phi = torch.where(inside.reshape(-1), d, -d).reshape(tuple(int(n) for n in self._ndiv))
        if self._verbose:
            print(f'Time to compute the signed distance to {C.shape[0]} surface cells '
                  f'({P.shape[0]} after splitting): {time.time() - tstart:.3f} s')
        return phi.cpu().numpy().astype(self._dtype_cpu, copy=False)

# =====================================================================================

    def _split_surface_cells(self, P: np.ndarray, size: float, max_cells: int = 50_000_000) -> np.ndarray:
        """
        Split segments or triangles until no edge is longer than `size`.

        Segments are divided evenly. Triangles are bisected at their longest edge
        (Rivara 1984), which keeps their shapes and splits thin triangles along
        their length only. The pieces cover the same surface, so distances and
        crossings are unchanged, and every piece then spans at most one grid
        spacing along each axis.

        Parameters
        ----------
        P : ndarray of float, shape (n, ndim, ndim)
            Vertex coordinates of each cell.
        size : float
            Largest edge length.

        Returns
        -------
        P : ndarray of float, shape (m, ndim, ndim)
            Vertex coordinates of the pieces.
        """
        P = np.ascontiguousarray(P, dtype=float)
        if self._ndim == 2:
            length = np.linalg.norm(P[:, 1] - P[:, 0], axis=1)
            m = np.maximum(1, np.ceil(length / size)).astype(np.int64)
            if int(m.sum()) > max_cells:
                raise ValueError(f"The surface would be split into {int(m.sum())} segments. "
                                 "Check the scale of the vertex coordinates.")
            idx = np.repeat(np.arange(P.shape[0]), m)
            k = np.arange(idx.size) - np.repeat(np.cumsum(m) - m, m)
            t0 = (k / m[idx])[:, None]
            t1 = ((k + 1) / m[idx])[:, None]
            a, b = P[idx, 0], P[idx, 1]
            # (1 - t)a + tb keeps the end points exact and shared points identical
            return np.stack([(1.0 - t0) * a + t0 * b, (1.0 - t1) * a + t1 * b], axis=1)
        done, n_done = [], 0
        while P.shape[0]:
            e = np.stack([np.linalg.norm(P[:, (j + 1) % 3] - P[:, j], axis=1) for j in range(3)], axis=1)
            small = e.max(axis=1) <= size
            done.append(P[small])
            n_done += int(small.sum())
            P, e = P[~small], e[~small]
            if n_done + 2 * P.shape[0] > max_cells:
                raise ValueError(f"The surface would be split into more than {max_cells} triangles. "
                                 "Check the scale of the vertex coordinates.")
            if P.shape[0] == 0:
                break
            k = np.argmax(e, axis=1)                                  # longest edge joins vertices k and k+1
            r = np.stack([k, (k + 1) % 3, (k + 2) % 3], axis=1)
            Q = np.take_along_axis(P, r[:, :, None], axis=1)
            mid = 0.5 * (Q[:, 0] + Q[:, 1])
            P = np.concatenate([np.stack([Q[:, 0], mid, Q[:, 2]], axis=1),
                                np.stack([mid, Q[:, 1], Q[:, 2]], axis=1)])
        return np.concatenate(done)

# =====================================================================================

    def _get_surface_distance2(self, P: torch.Tensor, band: float, chunk_pairs: int = 1_000_000) -> torch.Tensor:
        """
        Squared distance from the grid points to the nearest surface piece, within the band.

        Every piece spans at most one grid spacing along each axis, so the grid
        points within the band distance of it lie in a box of a fixed number of
        points. The exact point to segment or point to triangle distance is
        computed for all of them, and the smallest value per grid point is kept.
        Grid points farther away than the band get the squared band distance.

        Returns
        -------
        dist2 : torch.Tensor, shape (prod(ndiv),)
            Squared distance, at most `band**2`.
        """
        nd = self._ndim
        dev, f64 = P.device, torch.float64
        ndiv = [int(n) for n in self._ndiv]
        strides = [int(np.prod(ndiv[a + 1:])) for a in range(nd)]
        h = torch.as_tensor(self._ddiv, dtype=f64, device=dev)
        M = [int(np.floor(2.0 * band / self._ddiv[a])) + 2 for a in range(nd)]
        offs = torch.stack(torch.meshgrid(*[torch.arange(m, device=dev) for m in M], indexing='ij'),
                           dim=-1).reshape(-1, nd)
        # Point o of the box lies at (o*h - band) to (o*h - band + h) from the lowest corner of the piece,
        # whose extent is at most h, so points that are farther than the band from it in any case are left out
        lo_rel = offs.to(f64) * h - band
        gap = torch.maximum(lo_rel - h, -(lo_rel + h)).clamp_min(0.0)
        offs = offs[(gap ** 2).sum(-1) <= band * band]
        dist2 = torch.full((int(np.prod(ndiv)),), band * band, dtype=f64, device=dev)
        chunk = max(1, chunk_pairs // offs.shape[0])

        def dot(u, v):
            return sum(ui * vi for ui, vi in zip(u, v))

        def cross(u, v):
            return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]

        def seg2(r, e):
            # r: point minus start of the edge, e: edge vector, both as components
            t = (dot(r, e) / dot(e, e).clamp_min(1.0e-300)).clamp_(0.0, 1.0)
            return sum((ri - t * ei) ** 2 for ri, ei in zip(r, e))

        for s in range(0, P.shape[0], chunk):
            T = P[s:s + chunk]
            lo = torch.ceil((T.amin(dim=1) - band) / h - 0.5).long()
            # Components are kept as separate (t, K) tensors, which is faster than a last axis of length ndim
            idx = [lo[:, ax:ax + 1] + offs[None, :, ax] for ax in range(nd)]
            x = [(idx[ax].to(f64) + 0.5) * float(self._ddiv[ax]) for ax in range(nd)]
            A = [T[:, 0, ax:ax + 1] for ax in range(nd)]
            B = [T[:, 1, ax:ax + 1] for ax in range(nd)]
            ra = [x[ax] - A[ax] for ax in range(nd)]
            e_ab = [B[ax] - A[ax] for ax in range(nd)]
            if nd == 2:
                d2 = seg2(ra, e_ab)
            else:
                C = [T[:, 2, ax:ax + 1] for ax in range(3)]
                e_bc = [C[ax] - B[ax] for ax in range(3)]
                e_ca = [A[ax] - C[ax] for ax in range(3)]
                rb = [x[ax] - B[ax] for ax in range(3)]
                rc = [x[ax] - C[ax] for ax in range(3)]
                nrm = cross(e_ab, [-v for v in e_ca])
                nn = dot(nrm, nrm)
                # Over the triangle when the point lies on the inner side of all three edges
                over = ((dot(ra, cross(nrm, e_ab)) >= 0) & (dot(rb, cross(nrm, e_bc)) >= 0)
                        & (dot(rc, cross(nrm, e_ca)) >= 0) & (nn > 0))
                plane = dot(ra, nrm) ** 2 / nn.clamp_min(1.0e-300)
                edges = torch.minimum(torch.minimum(seg2(ra, e_ab), seg2(rb, e_bc)), seg2(rc, e_ca))
                d2 = torch.where(over, plane, edges)
            valid = torch.ones_like(d2, dtype=torch.bool)
            flat = torch.zeros_like(idx[0])
            for ax in range(nd):
                ia = idx[ax]
                if self._bc[ax] == 'PERIODIC':
                    ia = torch.remainder(ia, ndiv[ax])
                else:
                    valid &= (ia >= 0) & (ia < ndiv[ax])
                flat += ia * strides[ax]
            flat = torch.where(valid, flat, torch.zeros_like(flat))
            d2 = torch.where(valid, d2, torch.full_like(d2, float('inf')))
            dist2.scatter_reduce_(0, flat.reshape(-1), d2.reshape(-1), reduce='amin')
        return dist2

# =====================================================================================

    def _get_surface_inside(self, P: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Inside of a closed surface, from its crossings with the grid lines.

        Along each axis, the crossings of every grid line with the surface pieces
        are sorted, and the stretches between the first and second, third and
        fourth crossing and so on are inside. Periodic axes wrap the stretches
        around. In 2D, a segment crosses a line when one end point lies on or
        below it and the other above, which counts a crossing at a shared end
        point once. In 3D, the lines are moved by about 1e-7 grid spacings, so
        that they do not pass exactly through edges or vertices of the surface.
        Lines with an odd number of crossings give no result. The inside is the
        majority of the axes with a result, with ties decided by the lowest axis.

        Returns
        -------
        inside : torch.Tensor of bool, shape ndiv
            True inside the surface.
        disagree : torch.Tensor of bool, shape ndiv
            True where the axes disagree.
        n_odd : int
            Number of grid lines with an odd number of crossings.
        """
        nd = self._ndim
        dev, f64 = P.device, torch.float64
        ndiv = [int(n) for n in self._ndiv]
        shift = [0.0] * nd if nd == 2 else [1.0e-7 * np.sqrt(2.0) * self._ddiv[0], 1.0e-7 * np.sqrt(3.0) * self._ddiv[1],
                                            1.0e-7 * np.sqrt(5.0) * self._ddiv[2]]
        votes = torch.zeros(ndiv, dtype=torch.int32, device=dev)
        n_in = torch.zeros(ndiv, dtype=torch.int32, device=dev)
        n_out = torch.zeros(ndiv, dtype=torch.int32, device=dev)
        first = torch.zeros(ndiv, dtype=torch.bool, device=dev)
        has_first = torch.zeros(ndiv, dtype=torch.bool, device=dev)
        n_odd = 0
        for a in range(nd):
            qs = [q for q in range(nd) if q != a]
            n_lines = int(np.prod([ndiv[q] for q in qs]))
            line_strides = [int(np.prod([ndiv[q] for q in qs[i + 1:]])) for i in range(len(qs))]
            lo = [torch.ceil((P[:, :, q].amin(dim=1) - shift[q]) / self._ddiv[q] - 0.5).long() for q in qs]
            lines, xs = [], []
            for o in itertools.product((0, 1), repeat=len(qs)):
                j = [lo[i] + o[i] for i in range(len(qs))]
                y = [(j[i].to(f64) + 0.5) * self._ddiv[q] + shift[q] for i, q in enumerate(qs)]
                if nd == 2:
                    q = qs[0]
                    q0, q1 = P[:, 0, q], P[:, 1, q]
                    hit = ((q0 <= y[0]) & (y[0] < q1)) | ((q1 <= y[0]) & (y[0] < q0))
                    den = torch.where(hit, q1 - q0, torch.ones_like(q0))
                    x = P[:, 0, a] + (y[0] - q0) / den * (P[:, 1, a] - P[:, 0, a])
                else:
                    q, r = qs
                    A, B, C = P[:, 0], P[:, 1], P[:, 2]
                    det = (B[:, q] - A[:, q]) * (C[:, r] - A[:, r]) - (B[:, r] - A[:, r]) * (C[:, q] - A[:, q])
                    den = torch.where(det != 0, det, torch.ones_like(det))
                    yq, yr = y[0] - A[:, q], y[1] - A[:, r]
                    l1 = (yq * (C[:, r] - A[:, r]) - yr * (C[:, q] - A[:, q])) / den
                    l2 = ((B[:, q] - A[:, q]) * yr - (B[:, r] - A[:, r]) * yq) / den
                    l0 = 1.0 - l1 - l2
                    hit = (det != 0) & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
                    x = l0 * A[:, a] + l1 * B[:, a] + l2 * C[:, a]
                line = torch.zeros_like(j[0])
                for i, q in enumerate(qs):
                    if self._bc[q] == 'PERIODIC':
                        j[i] = torch.remainder(j[i], ndiv[q])
                    else:
                        hit &= (j[i] >= 0) & (j[i] < ndiv[q])
                    line += j[i] * line_strides[i]
                lines.append(line[hit])
                xs.append(x[hit])
            line, x = torch.cat(lines), torch.cat(xs)
            order = torch.argsort(x)
            line, x = line[order], x[order]
            order = torch.sort(line, stable=True).indices
            line, x = line[order], x[order]
            counts = torch.bincount(line, minlength=n_lines)
            odd = counts % 2 == 1
            n_odd += int(odd.sum())
            start = torch.cumsum(counts, 0) - counts
            rank = torch.arange(line.numel(), device=dev) - start[line]
            enter = torch.nonzero((rank % 2 == 0) & ~odd[line]).reshape(-1)
            ln = line[enter]
            n_a = ndiv[a]
            ia = torch.ceil(x[enter] / self._ddiv[a] - 0.5).long()
            ib = torch.ceil(x[enter + 1] / self._ddiv[a] - 0.5).long()
            if self._bc[a] == 'PERIODIC':
                full = ib - ia >= n_a
                m = torch.div(ia, n_a, rounding_mode='floor')
                ia, ib = ia - m * n_a, ib - m * n_a
                wrap = (ib > n_a) & ~full                             # stretch continues from the start
                ib_wrap = ib[wrap] - n_a
                ia = torch.where(full, torch.zeros_like(ia), ia)
                ib = torch.where(full | wrap, torch.full_like(ib, n_a), ib)
                pos = [ia, ib, torch.zeros_like(ib_wrap), ib_wrap]
                ln_all = [ln, ln, ln[wrap], ln[wrap]]
                val = [1, -1, 1, -1]
            else:
                pos = [ia.clamp(0, n_a), ib.clamp(0, n_a)]
                ln_all = [ln, ln]
                val = [1, -1]
            diff = torch.zeros(n_lines * (n_a + 1), dtype=torch.int32, device=dev)
            for p_, l_, v_ in zip(pos, ln_all, val):
                diff.index_add_(0, l_ * (n_a + 1) + p_, torch.full_like(p_, v_, dtype=torch.int32))
            cover = torch.cumsum(diff.reshape(n_lines, n_a + 1), dim=1)[:, :n_a] > 0
            cover = torch.movedim(cover.reshape(*[ndiv[q] for q in qs], n_a), -1, a)
            ok = torch.movedim((~odd).reshape(*[ndiv[q] for q in qs], 1).expand(*[ndiv[q] for q in qs], n_a), -1, a)
            votes += torch.where(ok, 2 * cover.int() - 1, torch.zeros_like(votes))
            n_in += (ok & cover).int()
            n_out += (ok & ~cover).int()
            first = torch.where(ok & ~has_first, cover, first)
            has_first |= ok
        inside = torch.where(votes != 0, votes > 0, first)
        return inside, (n_in > 0) & (n_out > 0), n_odd

# =====================================================================================

    def _get_pad_width(self, band: Optional[float]) -> List[Tuple[int, int]]:
        """
        Padding widths for periodic axes, used by methods without native periodicity.
        """
        pads = []
        for a in range(self._ndim):
            if self._bc[a] == 'PERIODIC':
                if band is None:
                    p = int(self._ndiv[a] // 2)
                else:
                    p = int(min(self._ndiv[a] // 2, np.ceil(band / self._ddiv[a]) + 2))
                pads.append((p, p))
            else:
                pads.append((0, 0))
        return pads

# =====================================================================================

    def _crop(self, array: np.ndarray, pads: List[Tuple[int, int]]) -> np.ndarray:
        """
        Remove padding added by `_get_pad_width()`.
        """
        sl = tuple(slice(p0, array.shape[a] - p1) for a, (p0, p1) in enumerate(pads))
        return array[sl]

# =====================================================================================

    def _get_sdf_edt(self, mask: np.ndarray, band: Optional[float]) -> np.ndarray:
        """
        Signed distance from a binary mask by an exact Euclidean distance transform.

        The transform gives distances between pixel or voxel centers. Half a grid
        spacing is subtracted so that the zero level lies on the faces between
        pixels or voxels. With unequal grid spacings, half of the smallest spacing
        is used, which is approximate.
        """
        big = float(np.sum(self._domain_size))
        if mask.all():
            return np.full(mask.shape, big if band is None else band)
        if not mask.any():
            return np.full(mask.shape, -big if band is None else -band)
        pads = self._get_pad_width(band)
        m = np.pad(mask, pads, mode='wrap') if any(p[0] for p in pads) else mask
        try:
            import edt as edt_module
            d_in  = edt_module.edt(m.astype(np.uint8), anisotropy=tuple(self._ddiv), black_border=False)
            d_out = edt_module.edt((~m).astype(np.uint8), anisotropy=tuple(self._ddiv), black_border=False)
        except ImportError:
            d_in  = ndi.distance_transform_edt(m, sampling=self._ddiv)
            d_out = ndi.distance_transform_edt(~m, sampling=self._ddiv)
        half = 0.5 * float(np.min(self._ddiv))
        phi = np.where(m, d_in - half, -(d_out - half))
        phi = self._crop(phi, pads)
        if band is not None:
            np.clip(phi, -band, band, out=phi)
        return phi

# =====================================================================================

    def _get_sdf_fmm(self, phi0: np.ndarray, band: Optional[float]) -> np.ndarray:
        """
        Signed distance by the fast marching method of scikit-fmm.
        """
        try:
            import skfmm
        except ImportError as e:
            raise ImportError("The 'FMM' method requires scikit-fmm. Install with 'pip install scikit-fmm'.") from e
        narrow = 0.0 if band is None else float(band) + float(np.max(self._ddiv))
        phi = skfmm.distance(phi0, dx=[float(h) for h in self._ddiv], order=2,
                             narrow=narrow, periodic=self.get_periodic())
        if np.ma.isMaskedArray(phi):
            fill = band if band is not None else float(np.sum(self._domain_size))
            phi = np.where(phi.mask, np.sign(phi0) * fill, phi.data)
        return np.asarray(phi, dtype=float)

# =====================================================================================

    def _get_interface_distance(self, phi0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Distance to the zero contour at grid points next to it.

        Along each axis, a sign change to a neighbor gives the crossing distance
        `h*phi0/(phi0 - phi0_neighbor)` by linear interpolation. The smallest
        distance per axis is combined as `(sum_k 1/d_k^2)^(-1/2)` (as in
        scikit-fmm and Jaiswal et al.). Points without a sign change get infinity.

        Returns
        -------
        d : torch.Tensor
            Unsigned distance at points next to the zero contour, infinity elsewhere.
        frozen : torch.Tensor
            True at points next to the zero contour.
        """
        inv2 = torch.zeros_like(phi0)
        frozen = phi0 == 0
        for a in range(self._ndim):
            h = float(self._ddiv[a])
            dk = torch.full_like(phi0, float('inf'))
            for step in (-1, 1):
                nb = self.get_shifted(phi0, a, step)
                cross = (phi0 * nb < 0) | ((nb == 0) & (phi0 != 0))
                dist = h * phi0 / torch.where(cross, phi0 - nb, torch.ones_like(phi0))
                dk = torch.where(cross, torch.minimum(dk, torch.abs(dist)), dk)
            has = torch.isfinite(dk)
            frozen = frozen | has
            inv2 = inv2 + torch.where(has, 1.0 / torch.clamp(dk, min=1.0e-12) ** 2, torch.zeros_like(dk))
        d = torch.where(inv2 > 0, 1.0 / torch.sqrt(torch.clamp(inv2, min=1.0e-300)), torch.full_like(phi0, float('inf')))
        d = torch.where(phi0 == 0, torch.zeros_like(d), d)
        return d, frozen

# =====================================================================================

    def _get_hyperplane_order(self, device: torch.device) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Flat grid indices sorted by `i + j (+ k)` and the start offset of each hyperplane.
        """
        key = ('hyperplanes', str(device))
        cached = self._mirror_index_cache.get(key)
        if cached is not None:
            return cached
        level = np.zeros(self._ndiv, dtype=np.int64)
        for a, c in enumerate(np.meshgrid(*[np.arange(n) for n in self._ndiv], indexing='ij')):
            level += c
        level = level.ravel()
        order = np.argsort(level, kind='stable')
        counts = np.bincount(level, minlength=int(level.max()) + 1)
        offsets = np.concatenate([[0], np.cumsum(counts)])
        result = (torch.as_tensor(order, dtype=torch.long, device=device), offsets)
        self._mirror_index_cache[key] = result
        return result

# =====================================================================================

    def _get_neighbor_flat(self, idx: torch.Tensor, coords: List[torch.Tensor], axis: int, step: int,
                           strides: List[int]) -> torch.Tensor:
        """
        Flat index of the neighbor of `idx` along `axis`, honoring the boundary condition.
        """
        n = int(self._ndiv[axis])
        c = coords[axis] + step
        if self._bc[axis] == 'PERIODIC':
            c = torch.remainder(c, n)
        else:
            c = torch.clamp(c, 0, n - 1)
        return idx + (c - coords[axis]) * strides[axis]

# =====================================================================================

    def _solve_eikonal_local(self, a_vals: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        Solve the Godunov upwind update `sum_k ((u - a_k)^+ / h_k)^2 = 1` pointwise.

        Parameters
        ----------
        a_vals : torch.Tensor, shape (ndim, n)
            Smallest neighbor value along each axis.
        h : torch.Tensor, shape (ndim,)
            Grid spacing along each axis.

        Returns
        -------
        u : torch.Tensor, shape (n,)
            Updated values (infinity where all neighbors are infinite).
        """
        a_sorted, perm = torch.sort(a_vals, dim=0)
        h_sorted = h[perm]
        inv = 1.0 / h_sorted ** 2
        u = a_sorted[0] + h_sorted[0]
        s1 = torch.zeros_like(u)
        s2 = torch.zeros_like(u)
        s0 = torch.zeros_like(u)
        for m in range(a_sorted.shape[0]):
            am = a_sorted[m]
            use = torch.isfinite(am) & ((m == 0) | (u > am))
            am_f = torch.where(use, am, torch.zeros_like(am))
            s0 = s0 + torch.where(use, inv[m], torch.zeros_like(am))
            s1 = s1 + torch.where(use, am_f * inv[m], torch.zeros_like(am))
            s2 = s2 + torch.where(use, am_f * am_f * inv[m], torch.zeros_like(am))
            if m == 0:
                continue
            disc = s1 * s1 - s0 * (s2 - 1.0)
            u_new = (s1 + torch.sqrt(torch.clamp(disc, min=0.0))) / torch.clamp(s0, min=1.0e-300)
            u = torch.where(use, u_new, u)
        return u

# =====================================================================================

    def _get_sdf_fsm(self, phi0: torch.Tensor, max_iter: int = 20, tol: float = 1.0e-10) -> torch.Tensor:
        """
        Signed distance by the fast sweeping method (Zhao 2005).

        Points next to the zero contour are initialized by linear interpolation
        and kept fixed. The remaining points are updated by Gauss–Seidel sweeps in
        all `2^ndim` diagonal orderings. Within each ordering, all points on a
        hyperplane `i + j (+ k) = const` are independent and are updated together
        (Detrixhe, Gibou and Min 2013), which vectorizes on CPU and GPU. Sweeps are
        repeated until the field stops changing, which also handles periodic axes.
        """
        d, frozen = self._get_interface_distance(phi0)
        shape = tuple(int(n) for n in self._ndiv)
        strides = [int(np.prod(shape[a + 1:])) for a in range(self._ndim)]
        order, offsets = self._get_hyperplane_order(phi0.device)
        h = torch.as_tensor(self._ddiv, dtype=phi0.dtype, device=phi0.device)

        d_flat      = d.reshape(-1).clone()
        frozen_flat = frozen.reshape(-1)
        n_levels    = len(offsets) - 1
        orientations = np.array(np.meshgrid(*[[1, -1]] * self._ndim, indexing='ij')).reshape(self._ndim, -1).T

        for it in range(max_iter):
            d_old = d_flat.clone()
            for orient in orientations:
                # Flip the axes with negative orientation, sweep forward, flip back
                flip_dims = [a for a in range(self._ndim) if orient[a] < 0]
                work = torch.flip(d_flat.reshape(shape), dims=flip_dims).reshape(-1) if flip_dims else d_flat
                fz   = torch.flip(frozen_flat.reshape(shape), dims=flip_dims).reshape(-1) if flip_dims else frozen_flat
                for lev in range(n_levels):
                    idx = order[offsets[lev]:offsets[lev + 1]]
                    coords = []
                    rem = idx
                    for a in range(self._ndim):
                        coords.append(torch.div(rem, strides[a], rounding_mode='floor'))
                        rem = rem - coords[a] * strides[a]
                    a_vals = torch.stack([torch.minimum(work[self._get_neighbor_flat(idx, coords, a, -1, strides)],
                                                        work[self._get_neighbor_flat(idx, coords, a, 1, strides)])
                                          for a in range(self._ndim)])
                    u = self._solve_eikonal_local(a_vals, h)
                    cur = work[idx]
                    work[idx] = torch.where(fz[idx], cur, torch.minimum(cur, u))
                if flip_dims:
                    d_flat = torch.flip(work.reshape(shape), dims=flip_dims).reshape(-1)
                else:
                    d_flat = work
            change = torch.max(torch.abs(torch.nan_to_num(d_flat - d_old, nan=0.0, posinf=0.0, neginf=0.0)))
            if float(change) <= tol:
                break
        d = d_flat.reshape(shape)
        big = float(np.sum(self._domain_size))
        d = torch.where(torch.isfinite(d), d, torch.full_like(d, big))
        return torch.where(phi0 >= 0, d, -d)

# =====================================================================================

    def _get_sdf_brute(self, phi0: np.ndarray, band: Optional[float]) -> np.ndarray:
        """
        Signed distance by exact distances to the extracted zero contour (2D only).

        The zero contour is extracted by marching squares and discretized into
        line segments. For each grid point the nearest segments are found with a
        kd tree on the segment midpoints and the exact point to segment distance
        is evaluated (Hallberg 2013, Shakoor et al. 2015).
        """
        if self._ndim != 2:
            raise NotImplementedError("The 'Brute' method is only implemented in 2D so far")
        from skimage import measure
        pads = self._get_pad_width(band)
        f = np.pad(phi0, pads, mode='wrap') if any(p[0] for p in pads) else phi0
        contours = measure.find_contours(f, 0.0)
        if len(contours) == 0:
            big = float(np.sum(self._domain_size)) if band is None else band
            return np.where(phi0 >= 0, big, -big)
        segs = []
        for c in contours:
            if c.shape[0] >= 2:
                segs.append(np.stack([c[:-1], c[1:]], axis=1))
        segs = np.concatenate(segs, axis=0)                       # (n_seg, 2 points, 2 coords), index space
        segs = (segs + 0.5) * self._ddiv                          # physical coordinates of cell centers
        p0 = segs[:, 0, :]
        p1 = segs[:, 1, :]
        mid = 0.5 * (p0 + p1)
        tree = cKDTree(mid)
        grids = np.meshgrid(*[(np.arange(f.shape[a]) + 0.5) * self._ddiv[a] for a in range(2)], indexing='ij')
        pts = np.stack([g.ravel() for g in grids], axis=1)
        k = min(12, mid.shape[0])
        _, nn = tree.query(pts, k=k)
        nn = nn.reshape(pts.shape[0], -1)
        a = p0[nn]
        b = p1[nn]
        ab = b - a
        ap = pts[:, None, :] - a
        t = np.clip(np.sum(ap * ab, axis=2) / np.maximum(np.sum(ab * ab, axis=2), 1.0e-300), 0.0, 1.0)
        closest = a + t[..., None] * ab
        dist = np.sqrt(np.min(np.sum((pts[:, None, :] - closest) ** 2, axis=2), axis=1)).reshape(f.shape)
        phi = np.where(f >= 0, dist, -dist)
        return self._crop(phi, pads)
