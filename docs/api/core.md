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
| `interface_mobility` | `1.0` | Interface mobility, a scalar, a field or a function of the two domains and the normal |
| `interface_energy` | `1.0` | Interface energy, a scalar, a field or a function of the two domains and the normal |
| `anisotropy_form` | `'heterogeneous'` | How local energies enter, 'heterogeneous', 'gradient' or 'stiffness' (2D) |
| `property_smoothing` | `2` | Neighbor averaging passes applied to property fields after extension |
| `curvature_form` | `'full'` | Discretization of the curvature term, 'full' or 'laplacian' (see below) |
| `update_scheme` | `'rk2'` | 'euler', 'rk2' or 'rk3' |
| `sdf_method` | `'EDT'` | Method used by `do_sdf()`, 'EDT', 'FMM', 'FSM' or 'Brute' |
| `reinit_method` | `'PDE'` | Method used by `do_reinitialization()`, 'PDE', 'FSM', 'FMM' or 'Brute' |
| `reinit_iterations` | `None` | Pseudo time iterations for 'PDE'. `None` covers the band |
| `band_width` | `6.0` | Band half width in grid spacings. Values outside are clamped |
| `correction_method` | `'MBO'` | Interaction correction, 'MBO', 'Losasso', 'Lagrange' or 'Source' |
| `source_strength` | `1.0` | Scale of the 'Source' correction relative to $\sqrt{\mu\gamma/\Delta t}$ |
| `contact_condition` | `'neumann'` | Condition where interfaces meet immobile domains, 'neumann' or 'none' |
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

## The Time Loop

A typical loop calls `do_step_update()` every step and, every 10 to 20 steps, reinitializes, corrects and reinitializes again.

```python
for step in range(1, n_steps + 1):
    sim.do_step_update()
    if step % 20 == 0:
        sim.do_reinitialization()
        sim.do_interaction_correction()
        sim.do_reinitialization()
        sim.do_recoloring()          # with coloring
        sim.do_property_update()     # with property functions
```

The reinitialization before the correction matters. Applied to fields that are not signed distance functions, the MBO correction gives wrong junction angles. In a T junction test with equal energies, correcting every step but reinitializing only every 20 steps left the angles near 160 degrees, while reinitializing before each correction brought them close to 120 degrees.

## Interface Properties

Interface energy and mobility can be constants, fields of local values, or functions `f(domain_a, domain_b, normal)` of the two domains on either side of an interface and the unit normal pointing from `domain_a` into `domain_b`. A function must be symmetric, `f(a, b, n) = f(b, a, -n)`. Domain orientations are set with `set_domain_orientations()` (angles in 2D, rotation matrices in 3D), and `get_misorientation_angle()`, `get_read_shockley_energy()` and `get_sigmoidal_mobility()` help build such functions.

`do_property_update()` evaluates the functions. It finds, at every grid point near an interface, the domains on either side with the neighbor identification of Hallberg and Bulatov (2019). Among the fields present at a point, the neighbor is the one whose normal is most nearly opposite to the own normal, which works unchanged at triple junctions and quadruple points. The values at the interface points are extended to the whole grid by taking the value of the nearest interface point, followed by `property_smoothing` passes of neighbor averaging.

The parameter `anisotropy_form` selects how a varying energy enters the evolution.

- **'heterogeneous'** multiplies the curvature term by the local $\mu\gamma$. It is the simplest form, but it does not reproduce Young's law at junctions with unequal energies (Murgas et al. 2021).
- **'gradient'** adds $-\mu\nabla\gamma\cdot\nabla\phi$ (Fausty et al. 2018), which acts where the energy varies, that is near junctions.
- **'stiffness'** (2D) replaces $\gamma$ by the interface stiffness $\gamma + \gamma''$, where the derivative is taken with respect to the inclination angle. This gives the weighted curvature flow of inclination dependent energies, including the torque contribution. Points where the stiffness is negative, where the problem is ill posed, are reported and raised to $0.05\gamma$.

In a T junction with the energy of one boundary 1.5 times that of the two others, the Young angle is 82.8 degrees. At a resolution of about 50 grid points per boundary and a measurement radius of 4 to 10 grid spacings, the 'heterogeneous' form gave about 118 degrees, the 'gradient' form 120 degrees with the MBO correction and 107 degrees with the 'Source' correction, against about 131 degrees for equal energies with the same measurement. All forms move the angle in the right direction, but none reached the Young angle in these tests. Quantitative junction behavior with unequal energies remains to be validated.

## Interaction Corrections

- **'MBO'** and **'Losasso'** are projections applied by `do_interaction_correction()`. They give the same zero contours.
- **'Lagrange'** adds $-\mu\lambda(\sum_j H(\phi_j) - 1)$ to the evolution of every field, with one global multiplier $\lambda$ evaluated from the previous step (Zhao et al. 1996, Hallberg and Bulatov 2019). A single multiplier leaves small voids at junctions.
- **'Source'** adds $-w_i\Lambda(\sum_j H(\phi_j) - 1)$ with $\Lambda$ = `source_strength` $\sqrt{\mu\gamma/\Delta t}$ and per domain weights $w_i$ set with `set_domain_source_weights()` (Li and Bernacki 2025, 2026).

With 'Lagrange' and 'Source', `do_interaction_correction()` only reports voids and overlaps.

## Immobile Domains and Contact

Domains given with `immobile_ids` in `do_sdf()`, or flagged with `set_domain_mobile()`, keep their level sets unchanged. With `contact_condition='neumann'`, every mobile level set is extended into the immobile domains constant along the normal of the immobile surface before each time step. Interfaces then meet immobile surfaces at 90 degrees, which is the equilibrium angle when both mobile domains have the same interface energy against the immobile domain. A grain boundary inclined at 59 degrees to an immobile substrate turned to 89 degrees at the contact in a test, against 79 degrees without the condition.

## VTK Output

- `write_vtk_image()` writes grid data as VTK image data (`.vti`). This format stores only the origin, spacing and dimensions of the grid, not the coordinates of every point, which makes it the most compact VTK format for uniform Cartesian grids. Values are written at the cell centers. Files are compressed with zlib.
- `write_vtk_interfaces()` writes the zero contours of all level set fields as polylines (2D) or triangulated surfaces (3D) in VTK polydata format (`.vtp`), with the field index and domain ID of each element. This is the way to show interfaces in ParaView. The maximum over all fields (`get_phi_max()`) is positive almost everywhere and only touches zero at interfaces, so contouring it at zero does not work.
- `write_vtk_collection()` writes a ParaView collection file (`.pvd`) that groups VTK files of several output times into a time series.
- `get_domain_map()` gives -1 at points where no level set is positive (voids).

## Numerical Notes

- **Reinitialization moves the interface slightly.** An explicit time step moves an interface by only about $\Delta t\,\mu\gamma\kappa \approx 0.1\,h^2\kappa$, so even a small shift per reinitialization changes the effective mobility if the fields are reinitialized every step. The 'PDE' method is second order with subcell resolution (du Chéné, Min and Gibou 2008). It moves the zero contour of a circle of radius 16 grid spacings by about $10^{-4}h$ per call. Reinitializing every step then gives a shrinking circle area rate within 2 percent of the exact value, and reinitializing every 20 steps within 0.2 percent.
- **Interaction correction needs signed distance functions.** The MBO correction gives the correct 120 degree junctions only if all fields are signed distance functions when it is applied (Esedoglu, Ruuth and Tsai 2010).
- **First order distance methods.** 'FSM' and 'FMM' build the first band next to the interface by linear interpolation, which limits their accuracy near the interface.
