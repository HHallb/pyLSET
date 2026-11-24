# Changelog

## 0.0.1 (24 November 2026)

First code skeleton.

### Added

- Class chain `setup_grid` → `setup_base` → `setup_pre` → `setup_io` → `setup_simulation`, structured as in pyPFC, and a placeholder `setup_mesh` for the planned finite element option.
- 2D and 3D grids with periodic or mirror boundary conditions per axis, and finite difference operators that honor them.
- `do_sdf()` with the methods 'EDT' (default), 'FMM' (scikit-fmm), 'FSM' (vectorized hyperplane fast sweeping) and 'Brute' (2D), with values at cell centers and boundaries on cell faces.
- Graph coloring of domains with a selectable separation (corner contacts count as neighbors), with mobile and immobile domains in separate fields, and dynamic recoloring (`do_recoloring()`) with a coalescence warning in `get_domain_map()`.
- Explicit time integration of curvature flow ('euler', 'rk2', 'rk3'), 'full' and 'laplacian' curvature forms, scalar or field valued interface mobility and interface energy (`interface_mobility`, `interface_energy`).
- `do_reinitialization()` with 'PDE' (Russo–Smereka subcell fix), 'FSM', 'FMM' and 'Brute'.
- `do_interaction_correction()` with 'MBO' and 'Losasso', and void and overlap reporting.
- A mobile or immobile flag per domain.
- Domain ID maps (with coloring resolved by connected components), domain volumes.
- Batched processing of level set fields (`field_batch_size`) in the time step, interaction correction and void count, to limit GPU memory.
- `get_heaviside_smoothed()`, `get_smooth_area()` (2D) and `get_smooth_volume()` (3D) for the area or volume enclosed by a level set.
- VTK output of grid data (`.vti`), interfaces (`.vtp`) and time series (`.pvd`), and pyLSET HDF5 save and load.
- Unit tests (24), run on CPU and GPU in double and single precision, and the example notebook `ex01_basic_2d.ipynb`.

### Known limitations

- Each reinitialization moves interfaces by an amount of order `h^2 kappa`. Reinitializing every 10 to 20 steps is recommended with explicit time stepping.
- 'Brute' is 2D only.
