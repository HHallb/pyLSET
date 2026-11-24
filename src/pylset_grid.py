# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

import numpy as np
from typing import Union, List, Sequence

BC_TYPES = ('PERIODIC', 'MIRROR')

class setup_grid:

    def __init__(self, domain_size: Union[List[float], np.ndarray], ndiv: Union[List[int], np.ndarray],
                 bc: Sequence[str] = ('Periodic', 'Periodic', 'Periodic')) -> None:
        """
        Initialize a fixed Cartesian grid in 2D or 3D.

        The dimensionality is set by the length of `ndiv` (2 or 3). Level set values
        are stored at cell centers, so grid point `i` along an axis sits at
        `x_i = (i + 0.5)*dx`, and interfaces taken from voxel data lie on cell faces.

        Parameters
        ----------
        domain_size : array_like of float, shape (ndim,)
            Physical size of the domain along each axis, [Lx, Ly] or [Lx, Ly, Lz].
        ndiv : array_like of int, shape (ndim,)
            Number of grid points (cells) along each axis, [nx, ny] or [nx, ny, nz].
        bc : sequence of str, optional
            Boundary condition along each axis, 'Periodic' or 'Mirror'. Only the
            first `ndim` entries are used.

        Raises
        ------
        ValueError
            If the dimensionality is not 2 or 3, if `domain_size` and `ndiv` differ
            in length, if any grid size is smaller than 3 or if a boundary condition
            is not recognized.
        """

        domain_size = np.atleast_1d(np.asarray(domain_size, dtype=float))
        ndiv        = np.atleast_1d(np.asarray(ndiv, dtype=int))

        if ndiv.size not in (2, 3):
            raise ValueError(f"ndiv must have 2 or 3 entries (2D or 3D), got ndiv={ndiv}")
        if domain_size.size != ndiv.size:
            raise ValueError(f"domain_size and ndiv must have the same length, got {domain_size} and {ndiv}")
        if np.any(ndiv < 3):
            raise ValueError(f"All grid sizes must be at least 3, got ndiv={ndiv}")
        if np.any(domain_size <= 0):
            raise ValueError(f"All domain sizes must be positive, got domain_size={domain_size}")

        self._ndim        = int(ndiv.size)
        self._ndiv        = ndiv
        self._domain_size = domain_size
        self._ddiv        = domain_size / ndiv
        self.set_bc(bc)

# =====================================================================================

    def set_ndiv(self, ndiv: Union[List[int], np.ndarray]) -> None:
        """
        Set the number of grid points along each axis, keeping the domain size.

        Parameters
        ----------
        ndiv : array_like of int, shape (ndim,)
            Number of grid points along each axis.

        Raises
        ------
        ValueError
            If the number of entries differs from the current dimensionality.
        """
        ndiv = np.atleast_1d(np.asarray(ndiv, dtype=int))
        if ndiv.size != self._ndim:
            raise ValueError(f"ndiv must have {self._ndim} entries, got ndiv={ndiv}")
        self._ndiv = ndiv
        self._ddiv = self._domain_size / ndiv

# =====================================================================================

    def get_ndiv(self) -> np.ndarray:
        """
        Get the number of grid points along each axis.

        Returns
        -------
        ndiv : ndarray of int, shape (ndim,)
            Number of grid points along each axis.
        """
        return self._ndiv

# =====================================================================================

    def get_ddiv(self) -> np.ndarray:
        """
        Get the grid spacing along each axis.

        Returns
        -------
        ddiv : ndarray of float, shape (ndim,)
            Grid spacing along each axis.
        """
        return self._ddiv

# =====================================================================================

    def get_domain_size(self) -> np.ndarray:
        """
        Get the physical size of the domain.

        Returns
        -------
        domain_size : ndarray of float, shape (ndim,)
            Size of the domain along each axis.
        """
        return self._domain_size

# =====================================================================================

    def get_ndim(self) -> int:
        """
        Get the dimensionality of the grid.

        Returns
        -------
        ndim : int
            2 or 3.
        """
        return self._ndim

# =====================================================================================

    def set_bc(self, bc: Sequence[str]) -> None:
        """
        Set the boundary conditions along each axis.

        Parameters
        ----------
        bc : sequence of str
            Boundary condition along each axis, 'Periodic' or 'Mirror' (case
            insensitive). At least `ndim` entries must be given.

        Raises
        ------
        ValueError
            If too few entries are given or a boundary condition is not recognized.
        """
        if len(bc) < self._ndim:
            raise ValueError(f"bc must have at least {self._ndim} entries, got bc={bc}")
        bc_upper = [str(b).upper() for b in bc[:self._ndim]]
        for b in bc_upper:
            if b not in BC_TYPES:
                raise ValueError(f"Unknown boundary condition '{b}', valid choices are 'Periodic' and 'Mirror'")
        self._bc = bc_upper

# =====================================================================================

    def get_bc(self) -> List[str]:
        """
        Get the boundary conditions along each axis.

        Returns
        -------
        bc : list of str
            'PERIODIC' or 'MIRROR' for each axis.
        """
        return list(self._bc)

# =====================================================================================

    def get_periodic(self) -> List[bool]:
        """
        Get a flag for each axis telling whether the axis is periodic.

        Returns
        -------
        periodic : list of bool
            True for periodic axes.
        """
        return [b == 'PERIODIC' for b in self._bc]

# =====================================================================================

    def get_coordinates(self, axis: int) -> np.ndarray:
        """
        Get the cell center coordinates along one axis.

        Parameters
        ----------
        axis : int
            Axis index, 0 for x, 1 for y and 2 for z.

        Returns
        -------
        x : ndarray of float, shape (ndiv[axis],)
            Coordinates `(i + 0.5)*ddiv[axis]`.
        """
        return (np.arange(self._ndiv[axis]) + 0.5) * self._ddiv[axis]

# =====================================================================================

    def get_meshgrid(self) -> List[np.ndarray]:
        """
        Get cell center coordinate arrays for the full grid.

        Returns
        -------
        coords : list of ndarray
            One array of shape `ndiv` per axis, with 'ij' indexing.
        """
        return np.meshgrid(*[self.get_coordinates(a) for a in range(self._ndim)], indexing='ij')
