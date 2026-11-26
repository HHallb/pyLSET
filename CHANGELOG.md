# Changelog

## Unreleased

### Added

- Advection by a prescribed velocity field (`set_velocity_field()`, `get_velocity()`, config keys `velocity_field` and `advection_scheme`). The mobile fields follow $\phi_t + \mathbf{u}\cdot\nabla\phi = R$, where $R$ holds the curvature, stored energy and correction terms. The velocity is a list of components (numbers or arrays) or a function of the coordinates and time, evaluated on the device at the stage times of the update scheme. The advection term is discretized with first order upwind, second order ENO or fifth order WENO differences (`get_advection_term()`), written as a central part minus the speed times a correction, so that both one sided derivatives share their differences. The automatic time step includes the advection rate. A scalar `interface_mobility` of zero is now allowed and turns off the curvature motion.
- A test of the nearest point search on the device against the exact distance transform.
- Advection scheme 'WENO5Z', fifth order WENO with the weights of Borges et al. (2008), now the default of `advection_scheme`. On the Zalesak disc it lowered the shape error by 30 to 45 percent on grids from 100^2 to 800^2, in the single vortex at 128^2 it halved the area loss, and on smooth fields its error was 3 times smaller than that of 'WENO5'. The advection term costs 8 to 13 percent more without compilation and the same with it.
- Tests of the advection term: convergence order, the Zalesak disc, functions against arrays, stage times, compiled against eager evaluation and slabs against whole fields.
- Junction weights of the 'Source' correction (`junction_weighting`, `junction_width`, `get_junction_weights()`). Near a junction between domains a, b and c, the pair energies are split into domain energies `e_a = (gamma_ab + gamma_ac - gamma_bc)/2` (Zhao et al. 1996) and domain a gets the weight `e_mean/e_a`. For a T junction this is the weight ratio of Li and Bernacki. In the traveling T junction test the dihedral angles and the junction speed follow the analytical solution within 2 degrees for energy ratios from 0.75 to 5, and within 6 to 9 degrees for 0.6, close to wetting.
- Stored energy driving force (`set_stored_energy()`, `get_stored_energy()`, config key `stored_energy`). An interface between domains a and b moves with the additional normal velocity `mu (E_b - E_a)`, discretized with Godunov upwinding, and the automatic time step accounts for it. A flat boundary moves at the exact speed and a circle follows `dR/dt = mu (dE - gamma/R)` to within 0.25 grid spacings, both below and above the critical radius.
- Pinned contact condition (`contact_condition='Pinned'`), which holds the mobile level sets inside immobile domains at fixed values so that interfaces stay fixed where they meet immobile surfaces, and the `pinned_labels` argument of `do_sdf()`, which continues the mobile domains into the immobile domains to set the pinned positions.
- Example notebook `ex02_triple_junction.ipynb` on a triple junction with anisotropic grain boundary energy.
- Configuration key `use_compile`, which evaluates the curvature term and the iterations of the 'PDE' reinitialization with functions compiled by `torch.compile`.
- Tests of the junction weights, the traveling T junction, the stored energy driving force, the pinned contact condition, the reinitialization of flat interfaces, the compiled reinitialization, the temporal order of the 'Euler', 'RK2' and 'RK3' schemes, the option names and the evaluation of interface functions per pair of domains (44 tests).

### Changed

- The curvature term and the advection term are evaluated in slabs of about 260 000 grid points along the first axis when they are not compiled. A time step then needs about 4 grid arrays of temporary memory per field in a batch in 3D instead of 11, and was 25 to 30 percent faster on a GPU and 25 percent faster on a CPU. The results are the same.
- `get_stable_dtime()` returns infinity when nothing limits the time step, and `get_dtime()` then asks for `dtime`.
- The option values of `contact_condition`, `device_type`, `update_scheme`, `curvature_form` and `anisotropy_form` are now written 'Neumann', 'Pinned' and 'None', 'GPU' and 'CPU', 'Euler', 'RK2' and 'RK3', 'Full' and 'Laplacian', and 'Heterogeneous', 'Gradient' and 'Stiffness', in the style of `correction_method`. The case is ignored, so the earlier spellings still work.
- The 'PDE' reinitialization works on fields with ghost layers, so that neighbor values are views and not copies, computes each limited second difference once, keeps the subcell interface distances only where the interface crosses a grid link and treats fields in groups of up to about 4 million grid points. The results are the same as before to rounding, a `do_reinitialization()` call is about 2.8 times faster in 2D and 3D on a GPU and 3 times faster on a CPU, and the transient memory fell from about 32 to about 10 grid arrays per field.
- The curvature term is evaluated from one padded copy of the fields, so that neighbor values are views, and the Runge–Kutta stages are formed in place. The results are bit for bit the same as before. The temporary memory of a time step fell from about 18 to about 11 grid arrays per field in 3D (9 in 2D), and a time step is 3 to 7 times faster on a CPU and about 1.3 times faster on a GPU. With `use_compile`, the curvature term is also compiled, which makes a 3D time step on a GPU about 5 times faster again and leaves about 3 grid arrays of temporary memory.
- `field_batch_size` defaults to 'Auto', which takes as many fields per batch as fit in about half a million grid points. The batch size hardly changes the speed any more, while the memory grows with it. In 3D at 128^3 with 37 fields, the peak memory of a time step fell from 144 to 11 grid arrays on top of the fields.
- `get_domain_map()` finds the largest field on the device, labels the components of all fields in one pass and matches them to the previous map in one step. The maps are the same as before, and a call is about 16 times faster (0.16 instead of 2.6 seconds in 3D at 128^3 with 37 fields).
- Interface energy and mobility functions that do not read their normal argument are evaluated once for each pair of domains instead of at every grid point. Together with a matrix product form of `get_misorientation_angle()`, this made `get_junction_weights()` about 3.5 times and `do_property_update()` about 4 times faster for the Read–Shockley energy in 3D.
- `do_recoloring()` moves a domain within a window around it, which reaches twice the distance of interest beyond the domain, instead of computing distance transforms of the whole grid for every moved domain. The windows come from the extents of all domains, found once per call on the simulation device. The fields after recoloring are the same as before. The cost of a move no longer grows with the grid size, which matters for large polycrystals.
- `get_label_adjacency()` runs on the simulation device with views of a padded label array and integer pair keys. The pairs are the same as before, and the search took 0.06 s instead of 2.5 s at 256^3 on a GPU.
- A new level set field (added by `do_recoloring()` when no existing field is free of conflicts) is assembled through host memory when the GPU has no room for the old and the new fields at the same time. This keeps the device memory at the size of the fields, instead of twice that size.
- `do_property_update()` finds the nearest interface points once per call instead of once per property, and on a GPU it finds them on the device by jump flooding instead of with a distance transform on the host. The interface neighbor identification treats one field at a time and samples the domain map on the device, with the same result as before. For a 3D polycrystal at 256^3 with 40 fields on a GPU, a property update with energy, mobility and stored energy took 5.6 instead of 18.8 seconds, and its device memory on top of the fields fell from 6.1 to 1.1 GB. The stored energy maps use 32 bit field indices.
- `do_sdf()` with the 'EDT' method builds the fields in parallel threads (`torch_threads`, limited so that the workers use at most a quarter of the physical memory). The fields are the same as before, and the construction was about 3 times faster with 4 threads.

### Fixed

- With `use_compile`, a process that ran several grid sizes, grid spacings or advection schemes passed the limit of torch on compiled versions of a function (8), after which torch ran the function uncompiled without notice. pyLSET now raises the limit to 64.
- The nearest interface point used to extend interface properties was measured in grid steps, which is wrong for unequal grid spacings. Distances now use the grid spacings.
- On a CPU, `to_device()` and `to_host()`, and with them `set_phi()` and `get_phi()`, could share memory with the fields, so that the time steps changed the array passed to `set_phi()` and arrays returned by `get_phi()` earlier. They now always copy.
- Large arrays in the configuration, such as a velocity field, are no longer written in full into the configuration stored by `save_hdf5()`.
- `write_vtk_interfaces()` gave about 0.06 percent of the triangles in 3D the ID of a neighboring domain, because the nearest domain was looked up from the rounded triangle center. The domain is now taken from the grid points of the cell that holds the triangle, which is also about 6 times faster.
- `get_misorientation_angle()` failed for 2D orientations with its default `symmetry='cubic'`. In 2D, 'cubic' now means the 4-fold symmetry of a square lattice.
- The subcell interface position in the 'PDE' reinitialization is now found with the cancellation free form of the quadratic root. In single precision, rounding noise in the second difference of nearly flat level sets selected the quadratic branch, whose roots then lost their accuracy, and the first reinitialization could move a flat interface by up to half a grid spacing.

## 0.0.1 (24 November 2026)

First code skeleton.

### Added

- Class chain `setup_grid` → `setup_base` → `setup_pre` → `setup_io` → `setup_simulation`, structured as in pyPFC, and a placeholder `setup_mesh` for the planned finite element option.
- 2D and 3D grids with periodic or mirror boundary conditions per axis, and finite difference operators that honor them.
- `do_sdf()` with the methods 'EDT' (default), 'FMM' (scikit-fmm), 'FSM' (vectorized hyperplane fast sweeping) and 'Brute' (2D), with values at cell centers and boundaries on cell faces.
- Graph coloring of domains with a selectable separation (corner contacts count as neighbors), with mobile and immobile domains in separate fields, and dynamic recoloring (`do_recoloring()`) with a coalescence warning in `get_domain_map()`.
- Explicit time integration of curvature flow ('Euler', 'RK2', 'RK3'), 'Full' and 'Laplacian' curvature forms, scalar or field valued interface mobility and interface energy (`interface_mobility`, `interface_energy`).
- `do_reinitialization()` with 'PDE' (second order with subcell resolution, du Chéné, Min and Gibou 2008), 'FSM', 'FMM' and 'Brute'.
- `do_interaction_correction()` with 'MBO' and 'Losasso', and source term corrections 'Lagrange' (Zhao et al. 1996) and 'Source' (Li and Bernacki 2025) with per domain weights, and void and overlap reporting.
- Interface energy and mobility as functions of the two domains and the normal, neighbor identification at junctions (`get_interface_neighbors()`), `do_property_update()`, domain orientations, misorientation angles (2D and cubic 3D), Read–Shockley energy and sigmoidal mobility, and the 'Heterogeneous', 'Gradient' and 'Stiffness' (2D) formulations.
- Neumann contact condition (zero normal derivative, giving 90 degree contact) where interfaces meet immobile domains (`contact_condition`).
- A mobile or immobile flag per domain.
- Domain ID maps (with coloring resolved by connected components), domain volumes.
- Batched processing of level set fields (`field_batch_size`) in the time step, interaction correction and void count, to limit GPU memory.
- `get_heaviside_smoothed()`, `get_smooth_area()` (2D) and `get_smooth_volume()` (3D) for the area or volume enclosed by a level set.
- VTK output of grid data (`.vti`), interfaces (`.vtp`) and time series (`.pvd`), and pyLSET HDF5 save and load.
- Unit tests (32), run on CPU and GPU in double and single precision, and the example notebook `ex01_basic_2d.ipynb`.

### Known limitations

- The interaction correction must be applied to reinitialized fields. The recommended loop reinitializes, corrects and reinitializes every 10 to 20 steps.
- Junction angles with unequal interface energies are only reproduced with the 'Source' correction and junction weights (see Unreleased). The projections 'MBO' and 'Losasso' and the 'Lagrange' correction give angles close to those of equal energies.
- 'Brute' is 2D only.
