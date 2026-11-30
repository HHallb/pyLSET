# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import numpy as np
import torch
import os
import json
import re
import time
from scipy import ndimage as ndi
from typing import Union, List, Dict, Any, Optional, Sequence, Tuple
from pylset_pre import setup_pre

PYLSET_HDF5_SCHEMA = '1.1.0'

class setup_io(setup_pre):

    def __init__(self, domain_size: np.ndarray, ndiv: np.ndarray, config: Dict[str, Any]) -> None:
        """
        Initialize the I/O class.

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
        super().__init__(domain_size, ndiv, config)

# =====================================================================================

    def _make_dir(self, filename: str) -> None:
        """
        Create the directory of a file if it does not exist.
        """
        out_dir = os.path.dirname(filename)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir)

# =====================================================================================

    def write_vtk_image(self, filename: str, array_data: List[np.ndarray], array_name: List[str]) -> None:
        """
        Save grid data to a VTK image data file (.vti) for visualization in ParaView.

        Values are written at cell centers, so the first point sits at half a
        grid spacing from the origin. 2D data are written as a single layer.

        Parameters
        ----------
        filename : str
            Output file name, with or without the .vti extension.
        array_data : list of ndarray
            Arrays with shape `ndiv`.
        array_name : list of str
            Names of the arrays, in the same order as `array_data`.

        Raises
        ------
        ValueError
            If the numbers of arrays and names differ or an array has the wrong shape.
        """
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk

        if self._verbose:
            tstart = time.time()
        if len(array_data) != len(array_name):
            raise ValueError("array_data and array_name must have the same length")
        if not filename.endswith('.vti'):
            filename = filename + '.vti'
        self._make_dir(filename)

        dims    = list(self._ndiv) + [1] * (3 - self._ndim)
        spacing = list(self._ddiv) + [1.0] * (3 - self._ndim)
        origin  = [0.5 * s for s in spacing[:self._ndim]] + [0.0] * (3 - self._ndim)

        image = vtk.vtkImageData()
        image.SetDimensions(*[int(d) for d in dims])
        image.SetSpacing(*[float(s) for s in spacing])
        image.SetOrigin(*[float(o) for o in origin])

        for data, name in zip(array_data, array_name):
            data = np.asarray(data)
            if tuple(data.shape) != tuple(self._ndiv):
                raise ValueError(f"Array '{name}' has shape {data.shape}, expected {tuple(self._ndiv)}")
            vtk_type = 'int' if np.issubdtype(data.dtype, np.integer) else 'float'
            flat = np.ascontiguousarray(data.ravel(order='F'))
            if vtk_type == 'int':
                vtk_array = numpy_to_vtk(flat.astype(np.int32), deep=True, array_type=vtk.VTK_INT)
            else:
                vtk_array = numpy_to_vtk(flat.astype(np.float32), deep=True, array_type=vtk.VTK_FLOAT)
            vtk_array.SetName(name)
            image.GetPointData().AddArray(vtk_array)

        writer = vtk.vtkXMLImageDataWriter()
        writer.SetFileName(filename)
        writer.SetInputData(image)
        writer.SetDataModeToBinary()
        writer.SetCompressorTypeToZLib()
        writer.Write()

        if self._verbose:
            print(f'Time to write VTK image file {filename}: {time.time() - tstart:.2f} s')

# =====================================================================================

    def _get_domain_near(self, pos: np.ndarray, field: int, domain_map: Optional[np.ndarray],
                         field_of_point: Optional[np.ndarray]) -> np.ndarray:
        """
        ID of a domain of `field` next to each position (in grid index units).

        The grid points of the cell containing each position are searched first,
        then the points within two cells. Positions without a domain of the field
        there take the domain of the field nearest to them. Returns -1 where the
        domain map is not available or the field holds no domain.
        """
        out = np.full(len(pos), -1, dtype=np.int64)
        if domain_map is None or field_of_point is None or len(pos) == 0:
            return out
        n = np.array(self._ndiv)
        periodic = np.array(self.get_periodic())
        base = np.floor(pos).astype(np.int64)
        todo = np.ones(len(pos), dtype=bool)
        for reach in (range(0, 2), range(-1, 3)):
            for off in np.array(np.meshgrid(*[list(reach)] * self._ndim, indexing='ij')).reshape(self._ndim, -1).T:
                if not todo.any():
                    return out
                q = base[todo] + off
                q = np.where(periodic, np.mod(q, n), np.clip(q, 0, n - 1))
                q = tuple(q.T)
                hit = field_of_point[q] == field
                rows = np.flatnonzero(todo)[hit]
                out[rows] = domain_map[q][hit]
                todo[rows] = False
        if todo.any():
            in_field = field_of_point == field
            if in_field.any():
                _, nearest = ndi.distance_transform_edt(~in_field, return_indices=True)
                q = tuple(np.clip(np.round(pos[todo]).astype(np.int64), 0, n - 1).T)
                src = tuple(nearest[(slice(None),) + q])
                out[todo] = domain_map[src]
        return out

# =====================================================================================

    def write_vtk_interfaces(self, filename: str, phi: Optional[np.ndarray] = None) -> None:
        """
        Save the interfaces (zero contours of the level set fields) to a VTK PolyData file (.vtp).

        In 2D the interfaces are written as polylines (marching squares), in 3D
        as triangulated surfaces (marching cubes). Each polyline or triangle
        carries the index of its level set field ('field') and the ID of the
        domain on its positive side ('domain_id'). An interface between two
        mobile domains appears once for each of the two domains. Periodic axes are
        padded by one grid point so that interfaces crossing them are closed.

        Unlike the maximum over all fields, which is positive almost everywhere
        and only touches zero at interfaces, these contours can be shown directly
        in ParaView, for example colored by 'domain_id'.

        Parameters
        ----------
        filename : str
            Output file name, with or without the .vtp extension.
        phi : ndarray, optional
            Level set fields with shape `(n_fields, *ndiv)`. Defaults to the
            current fields of the simulation.
        """
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        from skimage import measure

        if self._verbose:
            tstart = time.time()
        if not filename.endswith('.vtp'):
            filename = filename + '.vtp'
        self._make_dir(filename)
        if phi is None:
            phi = self.to_host(self._phi_d)
        domain_map = self.get_domain_map() if hasattr(self, 'get_domain_map') else None
        pads = [(1, 1) if p else (0, 0) for p in self.get_periodic()]
        offset = np.array([p[0] for p in pads], dtype=float)

        points, cells_2d, cells_3d, field_ids, domain_ids = [], [], [], [], []
        n_points = 0
        field_of_point = None
        if domain_map is not None and self._domain_field is not None:
            fod = np.full(int(self._domain_ids.max()) + 2, -1, dtype=np.int64)
            fod[self._domain_ids] = self._domain_field
            field_of_point = fod[domain_map]                    # -1 in voids (index -1 is the extra entry)
        for k in range(phi.shape[0]):
            f = np.pad(phi[k], pads, mode='wrap')
            if f.max() <= 0 or f.min() >= 0:
                continue
            if self._ndim == 2:
                for c in measure.find_contours(f, 0.0):
                    if c.shape[0] < 2:
                        continue
                    idx = c - offset
                    xy = (idx + 0.5) * self._ddiv
                    points.append(np.column_stack([xy, np.zeros(len(xy))]))
                    cells_2d.append(np.arange(n_points, n_points + len(xy)))
                    n_points += len(xy)
                    field_ids.append(k)
                    domain_ids.append(int(self._get_domain_near(idx[len(idx) // 2][None], k, domain_map, field_of_point)[0]))
            else:
                verts, faces, _, _ = measure.marching_cubes(f, level=0.0)
                idx = verts - offset
                xyz = (idx + 0.5) * self._ddiv
                points.append(xyz)
                cells_3d.append(faces + n_points)
                n_points += len(xyz)
                field_ids.append(np.full(len(faces), k, dtype=np.int32))
                domain_ids.append(self._get_domain_near(idx[faces].mean(axis=1), k, domain_map, field_of_point))
        if self._ndim == 3:
            field_ids = np.concatenate(field_ids) if field_ids else np.zeros(0, dtype=np.int32)
            domain_ids = np.concatenate(domain_ids) if domain_ids else np.zeros(0, dtype=np.int64)

        poly = vtk.vtkPolyData()
        vtk_points = vtk.vtkPoints()
        if points:
            vtk_points.SetData(numpy_to_vtk(np.vstack(points).astype(np.float32), deep=True))
        poly.SetPoints(vtk_points)
        cells = vtk.vtkCellArray()
        if self._ndim == 2:
            for line in cells_2d:
                polyline = vtk.vtkPolyLine()
                polyline.GetPointIds().SetNumberOfIds(len(line))
                for q, pid in enumerate(line):
                    polyline.GetPointIds().SetId(q, int(pid))
                cells.InsertNextCell(polyline)
            poly.SetLines(cells)
        elif cells_3d:
            faces = np.vstack(cells_3d).astype(np.int64)
            conn = np.column_stack([np.full(len(faces), 3, dtype=np.int64), faces]).ravel()
            cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(conn, deep=True))
            poly.SetPolys(cells)
        for name, data in (('field', field_ids), ('domain_id', domain_ids)):
            arr = numpy_to_vtk(np.asarray(data, dtype=np.int32), deep=True, array_type=vtk.VTK_INT)
            arr.SetName(name)
            poly.GetCellData().AddArray(arr)

        writer = vtk.vtkXMLPolyDataWriter()
        writer.SetFileName(filename)
        writer.SetInputData(poly)
        writer.SetDataModeToBinary()
        writer.Write()
        if self._verbose:
            print(f'Time to write VTK interface file {filename}: {time.time() - tstart:.2f} s')

# =====================================================================================

    def write_vtk_collection(self, filename: str, files: List[str], times: List[float]) -> None:
        """
        Write a ParaView collection file (.pvd) that groups VTK files as a time series.

        Parameters
        ----------
        filename : str
            Output file name, with or without the .pvd extension.
        files : list of str
            VTK files (for example .vti or .vtp), given relative to the folder of
            the collection file.
        times : list of float
            Simulation time of each file.

        Raises
        ------
        ValueError
            If the numbers of files and times differ.
        """
        if len(files) != len(times):
            raise ValueError("files and times must have the same length")
        if not filename.endswith('.pvd'):
            filename = filename + '.pvd'
        self._make_dir(filename)
        with open(filename, 'w') as f:
            f.write('<?xml version="1.0"?>\n')
            f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n  <Collection>\n')
            for name, t in zip(files, times):
                f.write(f'    <DataSet timestep="{float(t):.10g}" group="" part="0" file="{name}"/>\n')
            f.write('  </Collection>\n</VTKFile>\n')

# =====================================================================================

    def mesh_domain(self, domains: Union[int, Sequence[int], None] = None, size_max: Optional[float] = None,
                    size_growth: float = 0.5, surface_step: int = 1, n_workers: int = 1) -> Dict[str, Any]:
        """
        Mesh the interior of domains with triangles (2D) or tetrahedra (3D).

        The boundary of each domain is the zero contour of its level set,
        found by marching squares (2D) or marching cubes (3D) on the grid. The
        interior inside this boundary is then meshed by Gmsh, with elements
        that keep the size of the boundary segments at the boundary and grow
        towards the inside of the domain. Every element carries the ID of its
        domain. Whether triangles or tetrahedra are made follows from the
        dimension of the level set fields.

        Domains are meshed one by one, so the meshes of two neighboring
        domains do not share nodes, and small gaps remain where the zero
        contours of the domains do not meet, mainly at junctions. Domains that
        touch the boundary of the grid are closed by it, also on periodic axes,
        so a domain crossing a periodic boundary is meshed as separate pieces
        on the two sides. Inside immobile domains, the level sets of mobile
        domains are ignored.

        The mesh is meant for visualization, for example by `write_vtk_mesh()`
        and ParaView, where sets of domains can be selected by their ID.
        Requires the `gmsh` package.

        Parameters
        ----------
        domains : int or list of int, optional
            ID of the domain, or IDs of the domains, to mesh. By default all
            domains, mobile and immobile, are meshed.
        size_max : float, optional
            Largest element size inside a domain, in the length unit of the
            grid. Defaults to eight grid spacings times `surface_step`.
        size_growth : float, optional
            Increase of the element size per unit distance from the boundary
            of the domain.
        surface_step : int, optional
            Step, in grid points, of the marching squares or cubes. A step
            larger than 1 gives a coarser boundary with fewer elements.
        n_workers : int, optional
            Number of processes that mesh domains in parallel. Where processes
            cannot be forked (Windows), the calling script must guard its main
            code by `if __name__ == '__main__':`.

        Returns
        -------
        mesh : dict
            'points' : ndarray of float, shape (n_points, ndim)
                Node coordinates.
            'cells' : ndarray of int, shape (n_cells, ndim + 1)
                Node indices of the triangles or tetrahedra.
            'domain_id' : ndarray of int, shape (n_cells,)
                Domain ID of each element.
            'failed' : list of int
                IDs of domains for which Gmsh could not make a mesh.

        Raises
        ------
        ValueError
            If a requested domain does not exist or no level set fields are set.
        """
        if getattr(self, '_phi_d', None) is None or self._domain_ids is None:
            raise ValueError("Level set fields must be set before meshing")
        if self._verbose:
            tstart = time.time()
        ids = np.asarray(self._domain_ids)
        if domains is None:
            selected = ids
        else:
            selected = np.atleast_1d(np.asarray(domains, dtype=np.int64))
            missing = selected[~np.isin(selected, ids)]
            if missing.size:
                raise ValueError(f"Unknown domain IDs: {missing.tolist()}")
        h = np.asarray(self._ddiv, dtype=float)
        step = max(1, int(surface_step))
        size_min = float(h.min()) * step
        if size_max is None:
            size_max = 8.0 * size_min
        size_max = max(float(size_max), size_min)

        domain_map = self.get_domain_map()
        field_of = dict(zip(ids.tolist(), np.asarray(self._domain_field).tolist()))
        mobile_of = dict(zip(ids.tolist(), np.asarray(self._domain_mobile).tolist()))
        lut = np.full(int(ids.max()) + 2, -1, dtype=np.int64)        # field of each domain ID, -1 for voids
        lut[ids] = self._domain_field
        field_map = lut[domain_map]
        slices = ndi.find_objects(domain_map + 1)
        imm_fields = np.flatnonzero(~np.asarray(self._field_mobile))
        imm_d = torch.as_tensor(imm_fields, device=self._device) if imm_fields.size else None
        n = np.array(self._ndiv)
        margin = 2

        def tasks():
            for d in selected.tolist():
                sl = slices[d] if d < len(slices) else None
                if sl is None:
                    continue
                sl = tuple(slice(max(s.start - margin, 0), min(s.stop + margin, int(n[a]))) for a, s in enumerate(sl))
                k = field_of[d]
                with torch.no_grad():
                    f = self._phi_d[k][sl]
                    if mobile_of[d] and imm_d is not None:
                        f = torch.minimum(f, -torch.max(self._phi_d[imm_d][(slice(None),) + sl], dim=0).values)
                    f = f.detach().to(torch.float64).cpu().numpy()
                # Other domains of the same field are excluded
                other = (field_map[sl] == k) & (domain_map[sl] != d)
                f = np.where(other, -np.abs(f), f)
                if f.max() <= 0:
                    continue
                start = np.array([s.start for s in sl], dtype=float)
                touch = np.array([[s.start == 0, s.stop == int(n[a])] for a, s in enumerate(sl)])
                yield d, f, start, touch

        args = dict(h=h, step=step, size_min=size_min, size_max=size_max, size_growth=float(size_growth))
        results = []
        if n_workers > 1:
            # At most a few domains per worker are queued, so that the crops are not all held in memory at once
            # Workers are forked where possible, so that the calling script is not run again in each
            # worker. They use numpy, scikit-image and Gmsh only, never torch.
            import multiprocessing as mp
            import warnings
            from collections import deque
            method = 'fork' if 'fork' in mp.get_all_start_methods() else 'spawn'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', DeprecationWarning)
                pool = mp.get_context(method).Pool(int(n_workers))
            with pool:
                pending = deque()
                for t in tasks():
                    pending.append(pool.apply_async(_mesh_domain_worker, ((t, args),)))
                    while len(pending) >= 4 * int(n_workers):
                        results.append(pending.popleft().get())
                while pending:
                    results.append(pending.popleft().get())
        else:
            for t in tasks():
                results.append(_mesh_domain_worker((t, args)))

        nd = self._ndim
        points, cells, dids, failed = [], [], [], []
        offset = 0
        for d, pts, cel in results:
            if pts is None:
                failed.append(d)
                continue
            points.append(pts)
            cells.append(cel + offset)
            dids.append(np.full(len(cel), d, dtype=np.int64))
            offset += len(pts)
        mesh = {
            'points': np.vstack(points) if points else np.zeros((0, nd)),
            'cells': np.vstack(cells) if cells else np.zeros((0, nd + 1), dtype=np.int64),
            'domain_id': np.concatenate(dids) if dids else np.zeros(0, dtype=np.int64),
            'failed': failed,
        }
        if failed:
            print(f"Warning: Gmsh could not mesh domains {failed}")
        if self._verbose:
            print(f"Time to mesh {len(results)} domains, {len(mesh['cells'])} elements: {time.time() - tstart:.2f} s")
        return mesh

# =====================================================================================

    def write_vtk_mesh(self, filename: str, mesh: Dict[str, Any],
                       cell_data: Optional[Dict[str, np.ndarray]] = None) -> None:
        """
        Save a mesh from `mesh_domain()` to a VTK unstructured grid file (.vtu).

        Each triangle or tetrahedron carries the ID of its domain ('domain_id')
        and whether the domain is mobile ('mobile', 1 or 0). In ParaView, sets of
        domains can for example be shown by a Threshold filter on 'domain_id'.

        Parameters
        ----------
        filename : str
            Output file name, with or without the .vtu extension.
        mesh : dict
            Mesh with the entries 'points', 'cells' and 'domain_id', as returned
            by `mesh_domain()`.
        cell_data : dict of ndarray, optional
            Additional arrays with one value per element, by name. Values per
            domain are mapped to the elements by their domain ID, for example
            `{'size': size_of_domain[mesh['domain_id']]}`.

        Raises
        ------
        ValueError
            If an array in `cell_data` does not have one value per element.
        """
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

        if self._verbose:
            tstart = time.time()
        if not filename.endswith('.vtu'):
            filename = filename + '.vtu'
        self._make_dir(filename)
        pts = np.asarray(mesh['points'], dtype=np.float64)
        cells = np.asarray(mesh['cells'], dtype=np.int64)
        did = np.asarray(mesh['domain_id'], dtype=np.int64)
        if pts.shape[1] == 2:
            pts = np.column_stack([pts, np.zeros(len(pts))])
        nv = cells.shape[1]
        cell_type = vtk.VTK_TRIANGLE if nv == 3 else vtk.VTK_TETRA

        grid = vtk.vtkUnstructuredGrid()
        vtk_points = vtk.vtkPoints()
        vtk_points.SetData(numpy_to_vtk(pts.astype(np.float32), deep=True))
        grid.SetPoints(vtk_points)
        offsets = numpy_to_vtkIdTypeArray(np.arange(0, (len(cells) + 1) * nv, nv, dtype=np.int64), deep=True)
        conn = numpy_to_vtkIdTypeArray(np.ascontiguousarray(cells.ravel()), deep=True)
        cell_array = vtk.vtkCellArray()
        cell_array.SetData(offsets, conn)
        grid.SetCells(cell_type, cell_array)

        mobile = np.ones(len(did), dtype=np.int32)
        if self._domain_ids is not None and self._domain_mobile is not None and len(did):
            lut = np.ones(int(max(did.max(), np.max(self._domain_ids))) + 1, dtype=np.int32)
            lut[self._domain_ids] = np.asarray(self._domain_mobile, dtype=np.int32)
            mobile = lut[did]
        arrays = [('domain_id', did), ('mobile', mobile)] + list((cell_data or {}).items())
        for name, data in arrays:
            data = np.asarray(data)
            if data.shape[0] != len(cells):
                raise ValueError(f"Cell array '{name}' has {data.shape[0]} values, expected {len(cells)}")
            if np.issubdtype(data.dtype, np.integer) or data.dtype == bool:
                arr = numpy_to_vtk(np.ascontiguousarray(data, dtype=np.int32), deep=True, array_type=vtk.VTK_INT)
            else:
                arr = numpy_to_vtk(np.ascontiguousarray(data, dtype=np.float32), deep=True, array_type=vtk.VTK_FLOAT)
            arr.SetName(name)
            grid.GetCellData().AddArray(arr)

        writer = vtk.vtkXMLUnstructuredGridWriter()
        writer.SetFileName(filename)
        writer.SetInputData(grid)
        writer.SetDataModeToBinary()
        writer.SetCompressorTypeToZLib()
        writer.Write()
        if self._verbose:
            print(f'Time to write VTK mesh file {filename}: {time.time() - tstart:.2f} s')

# =====================================================================================

    def _config_to_json(self, config: Dict[str, Any]) -> str:
        """
        Serialize a configuration dictionary, converting data types to strings.
        """
        def convert(v):
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.floating,)):
                return float(v)
            if isinstance(v, (np.ndarray, torch.Tensor)):
                if (v.size if isinstance(v, np.ndarray) else v.numel()) > 64:
                    return f'array of shape {tuple(v.shape)}'
                return np.asarray(v.cpu() if isinstance(v, torch.Tensor) else v).tolist()
            if isinstance(v, (list, tuple)):
                return [convert(x) for x in v]
            if isinstance(v, (str, int, float, bool)) or v is None:
                return v
            return str(v)
        return json.dumps({k: convert(v) for k, v in config.items()}, indent=1)

# =====================================================================================

    def save_hdf5(self, filename: str, phi: Optional[np.ndarray] = None,
                  fields: Optional[Dict[str, np.ndarray]] = None,
                  user_data: Optional[Dict[str, Any]] = None,
                  compression: Optional[str] = 'gzip', compression_level: int = 4) -> None:
        """
        Save the pyLSET state to an HDF5 file.

        The file has the groups `/meta` (version and time stamp), `/simulation`
        (configuration, time, step and the multiplier of the 'Lagrange'
        correction), `/grid` (domain size, grid size, spacing and boundary
        conditions), `/domains` (domain IDs, field assignment, mobile flags, the
        initial domain map, the domain map found last by `get_domain_map()`, which
        is the reference for telling apart domains that share a field, and the
        stored energies, orientations and source weights of the domains if set), `/state` (level set fields),
        `/scalar_fields` (value, time and time scheme of each scalar field),
        `/fields` (additional arrays) and `/user` (user data). The file holds
        everything needed to continue the run with `load_hdf5(restore=True)`,
        except settings given as functions, such as property functions,
        velocity fields and the properties and conditions of scalar fields.

        Parameters
        ----------
        filename : str
            Output file name, with or without the .h5 extension.
        phi : ndarray, optional
            Level set fields with shape `(n_fields, *ndiv)`. Defaults to the
            current fields of the simulation, if any.
        fields : dict of ndarray, optional
            Additional arrays to store, keyed by name.
        user_data : dict, optional
            Scalars, strings or arrays to store under `/user`.
        compression : {'gzip', 'lzf', None}, optional
            Compression of array datasets.
        compression_level : int, optional
            Compression level for gzip (0 to 9).
        """
        import h5py

        if self._verbose:
            tstart = time.time()
        if not (filename.endswith('.h5') or filename.endswith('.hdf5')):
            filename = filename + '.h5'
        self._make_dir(filename)
        opts = {}
        if compression == 'gzip':
            opts = {'compression': 'gzip', 'compression_opts': compression_level}
        elif compression == 'lzf':
            opts = {'compression': 'lzf'}

        if phi is None and getattr(self, '_phi_d', None) is not None:
            phi = self.to_host(self._phi_d)

        with h5py.File(filename, 'w') as fh:
            fh.attrs['format'] = 'pyLSET'
            fh.attrs['schema_version'] = PYLSET_HDF5_SCHEMA

            g = fh.create_group('meta')
            g.attrs['created'] = self.get_time_stamp()

            g = fh.create_group('simulation')
            config = getattr(self, '_config', {})
            g.attrs['config_json'] = self._config_to_json(config)
            g.attrs['time'] = float(getattr(self, '_time', 0.0))
            g.attrs['step'] = int(getattr(self, '_step', 0))
            g.attrs['lambda'] = float(getattr(self, '_lambda', 0.0))

            g = fh.create_group('grid')
            g.create_dataset('domain_size', data=np.asarray(self._domain_size, dtype=float))
            g.create_dataset('ndiv', data=np.asarray(self._ndiv, dtype=np.int64))
            g.create_dataset('ddiv', data=np.asarray(self._ddiv, dtype=float))
            g.attrs['bc'] = json.dumps(self._bc)

            g = fh.create_group('domains')
            if self._domain_ids is not None:
                g.create_dataset('domain_ids', data=np.asarray(self._domain_ids))
                g.create_dataset('domain_field', data=np.asarray(self._domain_field))
                g.create_dataset('domain_mobile', data=np.asarray(self._domain_mobile))
                for name, attr in (('domain_map0', '_domain_map0'), ('domain_map_last', '_domain_map_prev')):
                    if getattr(self, attr, None) is not None:
                        g.create_dataset(name, data=np.asarray(getattr(self, attr), dtype=np.int64), **opts)
                stored = getattr(self, '_stored_energy', None)
                if stored is not None:
                    g.create_dataset('stored_energy_ids', data=np.asarray(list(stored.keys()), dtype=np.int64))
                    g.create_dataset('stored_energy', data=np.asarray(list(stored.values()), dtype=float))
                if getattr(self, '_domain_orientations', None) is not None:
                    g.create_dataset('orientations', data=np.asarray(self._domain_orientations, dtype=float))
                if getattr(self, '_source_weights', None) is not None:
                    g.create_dataset('source_weights', data=np.asarray(self._source_weights, dtype=float))

            g = fh.create_group('state')
            if phi is not None:
                g.create_dataset('phi', data=np.asarray(phi), **opts)

            g = fh.create_group('scalar_fields')
            for name, sf in getattr(self, '_scalar_fields', {}).items():
                gs = g.create_group(name)
                gs.create_dataset('value', data=sf.get_value(), **opts)
                gs.attrs['time'] = float(sf.get_time())
                gs.attrs['time_scheme'] = sf.get_time_scheme()

            g = fh.create_group('fields')
            for name, data in (fields or {}).items():
                g.create_dataset(name, data=np.asarray(data), **opts)

            g = fh.create_group('user')
            for name, data in (user_data or {}).items():
                if isinstance(data, (str, int, float, bool, np.integer, np.floating)):
                    g.attrs[name] = data
                else:
                    g.create_dataset(name, data=np.asarray(data))

        if self._verbose:
            print(f'Time to write HDF5 file {filename}: {time.time() - tstart:.2f} s')

# =====================================================================================

    def load_hdf5(self, filename: str, restore: bool = False) -> Dict[str, Any]:
        """
        Load a pyLSET HDF5 file written by `save_hdf5()`.

        With `restore=True`, the state in the file is also restored into this
        simulation, so that a run can be continued from the file. The simulation
        must have the grid of the file. The domains, level set fields, time,
        step, the multiplier of the 'Lagrange' correction and, if saved, the
        stored energies, orientations and source weights of the domains are
        restored, and the properties are recomputed at the next step. Scalar
        fields get their values and times. A scalar field that does not exist in
        the simulation is created with default properties and insulated faces,
        so its properties and conditions should be set again. Settings given as
        functions are not saved and must be set by the calling script, before or
        after the restore.

        Parameters
        ----------
        filename : str
            Input file name, with or without the .h5 extension.
        restore : bool, optional
            Restore the state into this simulation (default False).

        Returns
        -------
        data : dict
            Nested dictionary with the keys 'meta', 'simulation', 'grid',
            'domains', 'state', 'scalar_fields', 'fields' and 'user'.

        Raises
        ------
        ValueError
            If the file is not a pyLSET HDF5 file, or with `restore=True` if its
            grid differs from that of the simulation or it holds no level set fields.
        """
        import h5py

        if not os.path.exists(filename) and os.path.exists(filename + '.h5'):
            filename = filename + '.h5'
        data = {}
        with h5py.File(filename, 'r') as fh:
            if fh.attrs.get('format', '') != 'pyLSET':
                raise ValueError(f"{filename} is not a pyLSET HDF5 file")
            data['meta'] = dict(fh['meta'].attrs)
            data['meta']['schema_version'] = fh.attrs['schema_version']
            sim = fh['simulation']
            data['simulation'] = {'config': json.loads(sim.attrs['config_json']),
                                  'time': float(sim.attrs['time']),
                                  'step': int(sim.attrs['step']),
                                  'lambda': float(sim.attrs.get('lambda', 0.0))}
            grid = fh['grid']
            data['grid'] = {'domain_size': grid['domain_size'][()], 'ndiv': grid['ndiv'][()],
                            'ddiv': grid['ddiv'][()], 'bc': json.loads(grid.attrs['bc'])}
            data['domains'] = {k: fh['domains'][k][()] for k in fh['domains'].keys()}
            data['state']   = {k: fh['state'][k][()] for k in fh['state'].keys()}
            data['scalar_fields'] = {}
            if 'scalar_fields' in fh:                                     # from schema 1.1.0
                for name, gs in fh['scalar_fields'].items():
                    data['scalar_fields'][name] = {'value': gs['value'][()], 'time': float(gs.attrs['time']),
                                                   'time_scheme': str(gs.attrs['time_scheme'])}
            data['fields']  = {k: fh['fields'][k][()] for k in fh['fields'].keys()}
            user = {k: fh['user'][k][()] for k in fh['user'].keys()}
            user.update(dict(fh['user'].attrs))
            data['user'] = user
        if restore:
            self._restore_state(data, filename)
        return data

# =====================================================================================

    def _restore_state(self, data: Dict[str, Any], filename: str) -> None:
        """Restore the state read by `load_hdf5()` into this simulation."""
        grid = data['grid']
        if list(grid['ndiv']) != list(self._ndiv) or not np.allclose(grid['domain_size'], self._domain_size) \
                or [str(b).upper() for b in grid['bc']] != [str(b).upper() for b in self._bc]:
            raise ValueError(f"The grid of {filename} ({list(grid['ndiv'])} points, size {list(grid['domain_size'])}, "
                             f"boundaries {grid['bc']}) differs from that of the simulation")
        if 'phi' not in data['state']:
            raise ValueError(f"{filename} holds no level set fields")
        dom = data['domains']
        shared = np.bincount(np.asarray(dom['domain_field']).astype(np.int64)).max() > 1
        if shared and 'domain_map_last' not in dom and 'domain_map0' not in dom:
            raise ValueError(f"{filename} holds no domain map, which is needed to restore domains that share "
                             "fields (files written by pyLSET 0.0.1)")
        self._domain_ids = np.asarray(dom['domain_ids']).astype(np.int64)
        self._domain_field = np.asarray(dom['domain_field']).astype(np.int64)
        self._domain_mobile = np.asarray(dom['domain_mobile']).astype(bool)
        self._domain_map0 = np.asarray(dom['domain_map0']) if 'domain_map0' in dom else None
        self.set_phi(data['state']['phi'])
        self._domain_map_prev = np.asarray(dom['domain_map_last']) if 'domain_map_last' in dom else None
        self._time = data['simulation']['time']
        self._step = data['simulation']['step']
        self._lambda = data['simulation']['lambda']
        if 'stored_energy' in dom:
            self.set_stored_energy(dict(zip(dom['stored_energy_ids'].tolist(), dom['stored_energy'].tolist())))
        if 'orientations' in dom:
            self.set_domain_orientations(dom['orientations'])
        if 'source_weights' in dom:
            self.set_domain_source_weights(dict(zip(self._domain_ids.tolist(), dom['source_weights'].tolist())))
        self._properties_valid = False
        for name, sf in data['scalar_fields'].items():
            if name in self._scalar_fields:
                field = self._scalar_fields[name]
                field.set_value(sf['value'])
            else:
                print(f"Field {name!r} is not defined, created from {filename} with default properties and insulated faces")
                field = self.add_scalar_field(name, value=sf['value'], time_scheme=sf['time_scheme'])
            field._restore_time(sf['time'])

# =====================================================================================

    def load_surface(self, filename: str, scale: float = 1.0, offset: Optional[Sequence[float]] = None,
                     group: Union[str, int, None] = None,
                     mesh_size: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read a surface as line segments (2D) or triangles (3D) for `do_surface_sdf()`.

        The format follows from the extension of the file name.

        - '.stl': STL, ASCII or binary. Triangles, so 3D only.
        - '.vtp': VTK polygon data. Lines in 2D and polygons in 3D, which are
          split into triangles.
        - '.msh': Gmsh mesh. Line elements in 2D, and triangles and quadrangles
          in 3D, which are split into triangles. Only the corner nodes of
          elements of higher order are used.
        - '.geo', '.step', '.stp', '.iges', '.igs', '.brep': Gmsh geometry or
          CAD files, whose curves (2D) or surfaces (3D) are first meshed by Gmsh
          with elements of size `mesh_size`.

        The Gmsh formats need the `gmsh` package. In 2D, the third coordinate
        of the vertices must be constant and is dropped.

        Parameters
        ----------
        filename : str
            Name of the file.
        scale : float, optional
            Factor applied to the coordinates of the file, for example to
            convert millimeters to grid units.
        offset : sequence of float, optional
            Added to the coordinates after scaling, so that the surface lands at
            the right place in the domain.
        group : str or int, optional
            Name or tag of a physical group in a Gmsh file. Only its elements are
            read. Defaults to all elements of the dimension of the surface.
        mesh_size : float, optional
            Element size in the units of the file when Gmsh meshes a geometry
            or CAD file. Defaults to the smallest grid spacing divided by `scale`,
            which keeps the difference between a curved surface and its triangles
            to a small fraction of a grid spacing.

        Returns
        -------
        vertices : ndarray of float, shape (n_vertices, ndim)
            Vertex coordinates in the coordinates of the grid.
        cells : ndarray of int, shape (n_cells, ndim)
            Vertex indices of the segments (2D) or triangles (3D).

        Raises
        ------
        ValueError
            If the format is not known, does not fit the dimension of the
            simulation or holds no elements of the requested kind.
        """
        nd = self._ndim
        ext = os.path.splitext(filename)[1].lower()
        if not os.path.isfile(filename):
            raise FileNotFoundError(f"No such file: '{filename}'")
        if ext == '.stl':
            if nd != 3:
                raise ValueError("STL files hold triangles and can only be used in 3D")
            V, C = _read_stl(filename)
        elif ext == '.vtp':
            V, C = _read_vtp(filename, nd)
        elif ext in ('.msh', '.geo', '.step', '.stp', '.iges', '.igs', '.brep'):
            size = float(np.min(self._ddiv)) / float(scale) if mesh_size is None else float(mesh_size)
            V, C = _read_gmsh(filename, nd, group, None if ext == '.msh' else size)
        else:
            raise ValueError(f"Unknown surface format '{ext}', valid choices are '.stl', '.vtp', '.msh', "
                             "'.geo', '.step', '.stp', '.iges', '.igs' and '.brep'")
        if C.shape[0] == 0:
            raise ValueError(f"'{filename}' holds no {'line segments' if nd == 2 else 'triangles'}")
        if nd == 2:
            z = V[:, 2]
            if np.ptp(z) > 1.0e-9 * max(1.0, float(np.ptp(V[:, :2]))):
                raise ValueError("The vertices of a 2D surface must have a constant third coordinate")
            V = V[:, :2]
        # Merge repeated vertices, which STL files and split polygons contain
        V, inverse = np.unique(V, axis=0, return_inverse=True)
        C = inverse.reshape(-1)[C]
        V = V * float(scale)
        if offset is not None:
            offset = np.asarray(offset, dtype=float)
            if offset.shape != (nd,):
                raise ValueError(f"offset must have {nd} values")
            V = V + offset
        return V, C.astype(np.int64)

# =====================================================================================

    def write_info_file(self, filename: str = 'pylset_simulation.txt') -> None:
        """
        Write a text file with the simulation configuration and grid information.

        Parameters
        ----------
        filename : str, optional
            Output file name.
        """
        self._make_dir(filename)
        config = getattr(self, '_config', {})
        with open(filename, 'w') as f:
            f.write(f'pyLSET simulation, created {self.get_time_stamp()}\n\n')
            f.write(f'ndim        = {self._ndim}\n')
            f.write(f'ndiv        = {list(self._ndiv)}\n')
            f.write(f'domain_size = {list(self._domain_size)}\n')
            f.write(f'ddiv        = {list(self._ddiv)}\n')
            f.write(f'bc          = {self._bc}\n\n')
            for k, v in config.items():
                f.write(f'{k:24s} = {v}\n')


# =====================================================================================
# Meshing of domain interiors by Gmsh, at module level so that worker processes can use it
# =====================================================================================

def _winding_2d(loop: np.ndarray, p: np.ndarray) -> float:
    """Winding number of a closed polygon (m, 2) around a point."""
    a = loop - p
    b = np.roll(a, -1, axis=0)
    ang = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.einsum('ij,ij->i', a, b))
    return ang.sum() / (2 * np.pi)


def _winding_3d(verts: np.ndarray, faces: np.ndarray, p: np.ndarray) -> float:
    """Winding number of a closed triangulated surface around a point (solid angle sum)."""
    a, b, c = (verts[faces[:, i]] - p for i in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    num = np.einsum('ij,ij->i', a, np.cross(b, c))
    den = la * lb * lc + np.einsum('ij,ij->i', a, b) * lc + np.einsum('ij,ij->i', a, c) * lb \
        + np.einsum('ij,ij->i', b, c) * la
    return 2 * np.arctan2(num, den).sum() / (4 * np.pi)


def _get_domain_shells(f: np.ndarray, step: int, touch: np.ndarray):
    """
    Closed boundary pieces of the positive part of `f`.

    `f` is sampled every `step` points and padded by one negative layer, which
    closes the domain. Where the array touches the grid boundary (`touch`,
    shape (ndim, 2)), the layer value puts the zero contour on the grid
    boundary. Returns a list of (outer, holes), where each piece is a closed
    polygon (m, 2) in 2D or a tuple (verts, faces) in 3D, in index
    coordinates of the sampled and padded array.
    """
    from skimage import measure
    nd = f.ndim
    fs = f[(slice(None, None, step),) * nd]
    pad = np.pad(fs, 1, mode='constant')
    for ax in range(nd):
        length = f.shape[ax]
        last = (length - 1) // step * step
        for side, src, dst, gap in ((0, 1, 0, 0.5), (1, -2, -1, length - 0.5 - last)):
            factor = step / gap - 1.0 if touch[ax, side] else 1.0
            idx_src = [slice(None)] * nd
            idx_dst = [slice(None)] * nd
            idx_src[ax], idx_dst[ax] = src, dst
            pad[tuple(idx_dst)] = -np.abs(pad[tuple(idx_src)]) * max(factor, 1e-3)
    pieces = []
    if f.ndim == 2:
        for c in measure.find_contours(pad, 0.0):
            c = c[:-1] if np.allclose(c[0], c[-1]) else c
            keep = np.concatenate([[True], np.linalg.norm(np.diff(c, axis=0), axis=1) > 0.05])
            c = c[keep]
            if len(c) >= 3 and np.linalg.norm(c[-1] - c[0]) <= 0.05:
                c = c[:-1]
            if len(c) < 3:
                continue
            area = 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
            pieces.append((c, area))
    else:
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        try:
            verts, faces, _, _ = measure.marching_cubes(pad, 0.0, allow_degenerate=False)
        except (ValueError, RuntimeError):
            return []
        if len(faces) == 0:
            return []
        nv = len(verts)
        adj = sp.coo_matrix((np.ones(faces.size), (np.repeat(faces[:, 0], 3), faces.ravel())), shape=(nv, nv))
        n_comp, comp = csgraph.connected_components(adj, directed=False)
        fcomp = comp[faces[:, 0]]
        for c in range(n_comp):
            fc = faces[fcomp == c]
            if len(fc) < 4:
                continue
            used = np.unique(fc)
            remap = np.full(nv, -1, dtype=np.int64)
            remap[used] = np.arange(len(used))
            v, fcl = verts[used], remap[fc]
            p = v[fcl]
            vol = np.einsum('ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0
            pieces.append(((v, fcl), vol))
    # Outer boundaries have a negative signed measure (marching squares and cubes orientation), holes a positive one
    outers = [p for p, m in pieces if m < 0]
    holes = [p for p, m in pieces if m > 0]
    shells = [(o, []) for o in outers]
    for hole in holes:
        if not shells:
            break
        if len(shells) == 1:
            shells[0][1].append(hole)
            continue
        q = hole[0] if f.ndim == 2 else hole[0][0]
        for o, hl in shells:
            w = _winding_2d(o, q) if f.ndim == 2 else _winding_3d(o[0], o[1], q)
            if abs(w) > 0.5:
                hl.append(hole)
                break
    return shells


def _mesh_domain_worker(task):
    """Mesh one domain with Gmsh. Returns (domain_id, points, cells), with None on failure."""
    (d, f, start, touch), a = task
    import gmsh
    h = a['h']
    nd = f.ndim
    shells = _get_domain_shells(f, a['step'], touch)
    if not shells:
        return d, np.zeros((0, nd)), np.zeros((0, nd + 1), dtype=np.int64)

    def to_phys(idx):
        return ((idx - 1) * a['step'] + start + 0.5) * h          # sampled and padded index to physical coordinates

    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.option.setNumber('General.NumThreads', 1)
        gmsh.model.add(f'domain_{d}')
        node = 1
        bnd_tags = []

        def add_loop(points_idx):
            nonlocal node
            m = len(points_idx)
            tags = np.arange(node, node + m)
            node += m
            t = gmsh.model.addDiscreteEntity(1)
            xyz = np.column_stack([to_phys(points_idx), np.zeros(m)])
            gmsh.model.mesh.addNodes(1, t, tags, xyz.ravel())
            gmsh.model.mesh.addElementsByType(t, 1, [], np.column_stack([tags, np.roll(tags, -1)]).ravel())
            bnd_tags.append(t)
            return gmsh.model.geo.addCurveLoop([t])

        def add_surface(vf):
            nonlocal node
            v, fc = vf
            tags = np.arange(node, node + len(v))
            node += len(v)
            t = gmsh.model.addDiscreteEntity(2)
            gmsh.model.mesh.addNodes(2, t, tags, to_phys(v).ravel())
            gmsh.model.mesh.addElementsByType(t, 2, [], tags[fc].ravel())
            bnd_tags.append(t)
            return gmsh.model.geo.addSurfaceLoop([t])

        for outer, holes in shells:
            if nd == 2:
                loops = [add_loop(outer)] + [add_loop(hl) for hl in holes]
                gmsh.model.geo.addPlaneSurface(loops)
            else:
                loops = [add_surface(outer)] + [add_surface(hl) for hl in holes]
                gmsh.model.geo.addVolume(loops)
        gmsh.model.geo.synchronize()

        fd = gmsh.model.mesh.field.add('Distance')
        gmsh.model.mesh.field.setNumbers(fd, 'CurvesList' if nd == 2 else 'SurfacesList', bnd_tags)
        ft = gmsh.model.mesh.field.add('Threshold')
        gmsh.model.mesh.field.setNumber(ft, 'InField', fd)
        gmsh.model.mesh.field.setNumber(ft, 'SizeMin', a['size_min'])
        gmsh.model.mesh.field.setNumber(ft, 'SizeMax', a['size_max'])
        gmsh.model.mesh.field.setNumber(ft, 'DistMin', 0.0)
        gmsh.model.mesh.field.setNumber(ft, 'DistMax', max((a['size_max'] - a['size_min']) / a['size_growth'], 1e-12))
        gmsh.model.mesh.field.setAsBackgroundMesh(ft)
        for key in ('Mesh.MeshSizeExtendFromBoundary', 'Mesh.MeshSizeFromPoints', 'Mesh.MeshSizeFromCurvature'):
            gmsh.option.setNumber(key, 0)
        gmsh.model.mesh.generate(nd)

        etype = 2 if nd == 2 else 4
        conn = []
        for dim, tag in gmsh.model.getEntities(nd):
            _, enodes = gmsh.model.mesh.getElementsByType(etype, tag)
            conn.append(enodes)
        conn = np.concatenate(conn).astype(np.int64).reshape(-1, nd + 1)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        coords = coords.reshape(-1, 3)[:, :nd]
        order = np.argsort(tags)
        tags, coords = tags[order], coords[order]
        used = np.unique(conn)
        pos = np.searchsorted(tags, used)
        remap = np.searchsorted(used, conn)
        return d, coords[pos], remap
    except Exception:
        return d, None, None
    finally:
        gmsh.finalize()


# =====================================================================================
# Readers of surface files for load_surface(). Each returns (vertices (n, 3), cells (m, k)).

def _read_stl(filename):
    """Triangles of an ASCII or binary STL file."""
    with open(filename, 'rb') as f:
        data = f.read()
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], 'little')
        if len(data) == 84 + 50 * n:
            rec = np.frombuffer(data, dtype=np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')]),
                                count=n, offset=84)
            V = rec['v'].astype(float).reshape(-1, 3)
            return V, np.arange(V.shape[0]).reshape(-1, 3)
    text = data.decode('ascii', errors='replace')
    if not text.lstrip().lower().startswith('solid'):
        raise ValueError(f"'{filename}' is neither a binary nor an ASCII STL file")
    vals = re.findall(r'vertex\s+(\S+)\s+(\S+)\s+(\S+)', text)
    if len(vals) % 3:
        raise ValueError(f"'{filename}' has a number of vertices that is not a multiple of 3")
    V = np.array(vals, dtype=float).reshape(-1, 3)
    return V, np.arange(V.shape[0]).reshape(-1, 3)


def _read_vtp(filename, nd):
    """Lines (2D) or polygons split into triangles (3D) of a VTK polygon data file."""
    import vtk
    from vtk.util import numpy_support
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(filename)
    reader.Update()
    poly = reader.GetOutput()
    if poly.GetNumberOfPoints() == 0:
        return np.zeros((0, 3)), np.zeros((0, nd), dtype=np.int64)
    if nd == 3:
        tri = vtk.vtkTriangleFilter()
        tri.SetInputData(poly)
        tri.PassLinesOff()
        tri.PassVertsOff()
        tri.Update()
        poly = tri.GetOutput()
        cells = poly.GetPolys()
    else:
        cells = poly.GetLines()
    V = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
    offsets = numpy_support.vtk_to_numpy(cells.GetOffsetsArray()).astype(np.int64)
    conn = numpy_support.vtk_to_numpy(cells.GetConnectivityArray()).astype(np.int64)
    if nd == 3:
        return V, conn.reshape(-1, 3)
    # Polylines become their segments
    segs = [np.stack([conn[s:e - 1], conn[s + 1:e]], axis=1) for s, e in zip(offsets[:-1], offsets[1:]) if e - s >= 2]
    return V, np.concatenate(segs) if segs else np.zeros((0, 2), dtype=np.int64)


def _read_gmsh(filename, nd, group, mesh_size):
    """Elements of dimension nd - 1 of a Gmsh file, meshed first if mesh_size is given."""
    import gmsh
    own = not gmsh.isInitialized()
    if own:
        gmsh.initialize(readConfigFiles=False)
    else:
        previous = gmsh.model.getCurrent()
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.model.add('pylset_surface')
        dim = nd - 1
        try:
            gmsh.merge(filename)
            if mesh_size is not None:
                gmsh.option.setNumber('Mesh.MeshSizeMax', mesh_size)
                gmsh.model.mesh.generate(dim)
        except Exception as e:
            raise ValueError(f"Gmsh could not read or mesh '{filename}': {e}") from e
        if group is None:
            entities = [t for _, t in gmsh.model.getEntities(dim)]
        else:
            tag = None
            for d, t in gmsh.model.getPhysicalGroups(dim):
                if (isinstance(group, str) and gmsh.model.getPhysicalName(d, t) == group) or \
                   (not isinstance(group, str) and t == int(group)):
                    tag = t
            if tag is None:
                names = [gmsh.model.getPhysicalName(d, t) or str(t) for d, t in gmsh.model.getPhysicalGroups(dim)]
                raise ValueError(f"No physical group '{group}' of dimension {dim} in '{filename}', "
                                 f"available: {', '.join(names) or 'none'}")
            entities = list(gmsh.model.getEntitiesForPhysicalGroup(dim, tag))
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        index = np.full(int(node_tags.max()) + 1 if node_tags.size else 1, -1, dtype=np.int64)
        index[node_tags.astype(np.int64)] = np.arange(node_tags.size)
        V = coords.reshape(-1, 3).astype(float)
        cells = []
        for ent in entities:
            types, _, nodes = gmsh.model.mesh.getElements(dim, ent)
            for typ, nt in zip(types, nodes):
                _, edim, _, n_nodes, _, n_primary = gmsh.model.mesh.getElementProperties(typ)
                if edim != dim:
                    continue
                corner = index[np.asarray(nt, dtype=np.int64).reshape(-1, n_nodes)[:, :n_primary]]
                if dim == 1:
                    cells.append(corner[:, :2])
                elif n_primary == 3:
                    cells.append(corner)
                elif n_primary == 4:
                    cells.append(corner[:, [0, 1, 2]])
                    cells.append(corner[:, [0, 2, 3]])
        C = np.concatenate(cells) if cells else np.zeros((0, nd), dtype=np.int64)
        return V, C
    finally:
        if own:
            gmsh.finalize()
        else:
            gmsh.model.remove()
            if previous:
                gmsh.model.setCurrent(previous)
