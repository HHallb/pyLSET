# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import numpy as np
import torch
import os
import json
import time
from scipy import ndimage as ndi
from typing import Union, List, Dict, Any, Optional
from pylset_pre import setup_pre

PYLSET_HDF5_SCHEMA = '1.0.0'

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
        (configuration, time and step), `/grid` (domain size, grid size, spacing
        and boundary conditions), `/domains` (domain IDs, field assignment and
        mobile flags), `/state` (level set fields), `/fields` (additional arrays)
        and `/user` (user data).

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

            g = fh.create_group('state')
            if phi is not None:
                g.create_dataset('phi', data=np.asarray(phi), **opts)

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

    def load_hdf5(self, filename: str) -> Dict[str, Any]:
        """
        Load a pyLSET HDF5 file written by `save_hdf5()`.

        Parameters
        ----------
        filename : str
            Input file name, with or without the .h5 extension.

        Returns
        -------
        data : dict
            Nested dictionary with the keys 'meta', 'simulation', 'grid',
            'domains', 'state', 'fields' and 'user'.

        Raises
        ------
        ValueError
            If the file is not a pyLSET HDF5 file.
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
                                  'step': int(sim.attrs['step'])}
            grid = fh['grid']
            data['grid'] = {'domain_size': grid['domain_size'][()], 'ndiv': grid['ndiv'][()],
                            'ddiv': grid['ddiv'][()], 'bc': json.loads(grid.attrs['bc'])}
            data['domains'] = {k: fh['domains'][k][()] for k in fh['domains'].keys()}
            data['state']   = {k: fh['state'][k][()] for k in fh['state'].keys()}
            data['fields']  = {k: fh['fields'][k][()] for k in fh['fields'].keys()}
            user = {k: fh['user'][k][()] for k in fh['user'].keys()}
            user.update(dict(fh['user'].attrs))
            data['user'] = user
        return data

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
