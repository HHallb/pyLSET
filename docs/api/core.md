# Core Classes

This section documents the structure, the conventions and the configuration parameters of pyLSET.

## Class Structure

The classes form an inheritance chain, from the most basic to the main class.

```
pylset_grid -> pylset_base -> pylset_pre -> pylset_io -> pylset (main)
```

| File | Class | Content |
|---|---|---|
| `pylset_grid.py` | `setup_grid` | Grid size, spacing and boundary condition along each axis |
| `pylset_base.py` | `setup_base` | Device and precision handling, finite difference operators |
| `pylset_pre.py` | `setup_pre` | Label maps, coloring, signed distance construction (`do_sdf()`) |
| `pylset_io.py` | `setup_io` | VTK and HDF5 output, HDF5 input |
| `pylset.py` | `setup_simulation` | Time integration, reinitialization, interaction correction, domain bookkeeping |
| `pylset_mesh.py` | `setup_mesh` | Finite element discretization (planned) |

## Conventions

### Level sets

- A level set function is denoted `phi`. It is a signed distance function, positive inside a domain, zero on its boundary and negative outside.
- With this convention the outward normal is $n = -\nabla\phi/|\nabla\phi|$ and the mean curvature (sum of principal curvatures, positive for a convex domain) is $\kappa = \nabla\cdot n$. For a signed distance function $\kappa = -\Delta\phi$.
- A boundary moving with outward normal speed $V$ obeys $\partial_t\phi = V|\nabla\phi|$. Isotropic curvature flow, $V = -\mu\gamma\kappa$, becomes $\partial_t\phi = \mu\gamma\,|\nabla\phi|\,\nabla\cdot(\nabla\phi/|\nabla\phi|)$, which equals $\mu\gamma\Delta\phi$ for a signed distance function.
- Much of the numerical literature uses the opposite sign of $\phi$. Formulas taken from it must be checked for sign.

### Grid and voxel convention

- The dimensionality (2D or 3D) is set by the length of `ndiv`.
- Values are stored at cell centers, $x_i = (i + 1/2)\,h$. Boundaries taken from pixel or voxel label data lie on the faces between cells with different labels, so a cell next to a boundary normal to a grid axis gets the value $\pm h/2$.
- Boundary conditions are set per axis with `bc_x`, `bc_y` and `bc_z`. 'Periodic' wraps around. 'Mirror' reflects the field evenly about the domain face, which is a zero flux condition.

### Domains, fields and coloring

- Every distinct label in the input to `do_sdf()` defines a domain, for example a grain, a particle or a free surface region.
- Without coloring each domain has its own level set field. With coloring (`use_coloring=True`) domains that are not neighbors share a field, which reduces memory use. Two domains may share a field only if their distance in the neighbor graph exceeds `coloring_separation`. Domains touching at a corner count as neighbors.
- During the evolution, topological changes can bring two domains of the same field close to each other. `do_recoloring()` detects such pairs and moves the smaller domain to another field before the two meet. Call it at regular intervals, for example together with `do_reinitialization()`. `get_domain_map()` prints a warning if domains sharing a field have merged.
- Each domain carries a flag stating whether its level set is evolved (mobile) or immobile (`set_domain_mobile()`). Immobile and mobile domains never share a field.

### Naming

- Names of variables, functions and methods use snake case.
- A trailing `_d` marks a quantity residing on the computing device (CPU or GPU).
- Private methods and attributes start with a single underscore.

## Configuration Parameters

All parameters can be given in a configuration dictionary or as keyword arguments to `setup_simulation`. Unknown keys are reported and ignored.

| Parameter | Default | Description |
|---|---|---|
| `dtime` | `None` | Time step. `None` gives the explicit stability limit times `cfl` |
| `cfl` | `0.5` | Safety factor for the automatic time step |
| `bc_x`, `bc_y`, `bc_z` | `'Periodic'` | Boundary condition per axis, 'Periodic' or 'Mirror' |
| `interface_mobility` | `1.0` | Interface mobility, a scalar or a field |
| `interface_energy` | `1.0` | Interface energy, a scalar or a field |
| `curvature_form` | `'full'` | Discretization of the curvature term, 'full' or 'laplacian' (see below) |
| `update_scheme` | `'rk2'` | 'euler', 'rk2' or 'rk3' |
| `sdf_method` | `'EDT'` | Method used by `do_sdf()`, 'EDT', 'FMM', 'FSM' or 'Brute' |
| `reinit_method` | `'PDE'` | Method used by `do_reinitialization()`, 'PDE', 'FSM', 'FMM' or 'Brute' |
| `reinit_iterations` | `None` | Pseudo time iterations for 'PDE'. `None` covers the band |
| `band_width` | `6.0` | Band half width in grid spacings. Values outside are clamped |
| `correction_method` | `'MBO'` | Interaction correction, 'MBO' or 'Losasso' |
| `use_coloring` | `False` | Group domains in shared fields |
| `coloring_separation` | `2` | Graph distance separation for shared fields |
| `field_batch_size` | `8` | Number of fields processed together in a time step, `None` for all at once |
| `device_type` | `'gpu'` | 'cpu' or 'gpu' |
| `device_number` | `0` | GPU number |
| `dtype_cpu` | `np.double` | Floating point type of host arrays |
| `dtype_gpu` | `torch.float64` | Floating point type of device tensors, `torch.float32` or `torch.float64` |
| `verbose` | `False` | Print timing and status information |
| `torch_threads` | number of CPUs | CPU threads used by PyTorch |
| `torch_threads_interop` | number of CPUs | Interop threads used by PyTorch |

## The Curvature Term

Isotropic curvature driven motion is governed by

$$
\partial_t\phi = \mu\gamma\,|\nabla\phi|\,\nabla\cdot\frac{\nabla\phi}{|\nabla\phi|}.
$$

The parameter `curvature_form` selects how the right hand side is evaluated.

- **'full'** evaluates the expression above with central differences, written as $(|\nabla\phi|^2\Delta\phi - \nabla\phi\cdot H\nabla\phi)/|\nabla\phi|^2$, where $H$ is the Hessian of $\phi$. It gives the correct normal velocity $\mu\gamma\kappa$ of every level set of $\phi$ whether or not $\phi$ is a signed distance function.
- **'laplacian'** evaluates $\mu\gamma\Delta\phi$. For a signed distance function, $|\nabla\phi| = 1$ and the two expressions are equal (Osher and Fedkiw 2003, Bernacki et al. 2011). The Laplacian is cheaper and linear in $\phi$, which is what semi implicit and spectral schemes need. Between reinitializations $\phi$ drifts from a signed distance function, and the Laplacian then no longer equals the curvature term. For a shrinking circle with reinitialization every 20 steps, the 'laplacian' form gives an area rate about 12 percent too high and the 'full' form one within 0.5 percent of the exact value.

## VTK Output

- `write_vtk_image()` writes grid data as VTK image data (`.vti`). This format stores only the origin, spacing and dimensions of the grid, not the coordinates of every point, which makes it the most compact VTK format for uniform Cartesian grids. Values are written at the cell centers. Files are compressed with zlib.
- `write_vtk_interfaces()` writes the zero contours of all level set fields as polylines (2D) or triangulated surfaces (3D) in VTK polydata format (`.vtp`), with the field index and domain ID of each element. This is the way to show interfaces in ParaView. The maximum over all fields (`get_phi_max()`) is positive almost everywhere and only touches zero at interfaces, so contouring it at zero does not work.
- `write_vtk_collection()` writes a ParaView collection file (`.pvd`) that groups VTK files of several output times into a time series.
- `get_domain_map()` gives -1 at points where no level set is positive (voids).

## Numerical Notes

- **Reinitialization moves the interface slightly.** Each reinitialization shifts the zero contour by an amount of order $h^2\kappa$, while an explicit time step moves it by only about $\Delta t\,\mu\gamma\kappa \approx 0.1\,h^2\kappa$. Reinitializing every step therefore changes the effective mobility by an amount that does not vanish with grid refinement. Reinitialize every few steps (for example every 10 to 20) unless the Laplacian form of the curvature term is used, which needs signed distance functions at every step.
- **Interaction correction needs signed distance functions.** The MBO correction gives the correct 120 degree junctions only if all fields are signed distance functions when it is applied (Esedoglu, Ruuth and Tsai 2010).
- **First order distance methods.** 'FSM' and 'FMM' build the first band next to the interface by linear interpolation, which limits their accuracy near the interface.
