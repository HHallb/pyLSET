# Changelog

## Unreleased

### Added

- Junction weights of the 'Source' correction (`junction_weighting`, `junction_width`, `get_junction_weights()`). Near a junction between domains a, b and c, the pair energies are split into domain energies `e_a = (gamma_ab + gamma_ac - gamma_bc)/2` (Zhao et al. 1996) and domain a gets the weight `e_mean/e_a`. For a T junction this is the weight ratio of Li and Bernacki. In the traveling T junction test the dihedral angles and the junction speed follow the analytical solution within 2 degrees for energy ratios from 0.75 to 5, and within 6 to 9 degrees for 0.6, close to wetting.
- Stored energy driving force (`set_stored_energy()`, `get_stored_energy()`, config key `stored_energy`). An interface between domains a and b moves with the additional normal velocity `mu (E_b - E_a)`, discretized with Godunov upwinding, and the automatic time step accounts for it. A flat boundary moves at the exact speed and a circle follows `dR/dt = mu (dE - gamma/R)` to within 0.25 grid spacings, both below and above the critical radius.
- Pinned contact condition (`contact_condition='pinned'`), which holds the mobile level sets inside immobile domains at fixed values so that interfaces stay fixed where they meet immobile surfaces, and the `pinned_labels` argument of `do_sdf()`, which continues the mobile domains into the immobile domains to set the pinned positions.
- Example notebook `ex02_triple_junction.ipynb` on a triple junction with anisotropic grain boundary energy.
- Tests of the junction weights, the traveling T junction, the stored energy driving force, the pinned contact condition and the reinitialization of flat interfaces (40 tests).

### Fixed

- The subcell interface position in the 'PDE' reinitialization is now found with the cancellation free form of the quadratic root. In single precision, rounding noise in the second difference of nearly flat level sets selected the quadratic branch, whose roots then lost their accuracy, and the first reinitialization could move a flat interface by up to half a grid spacing.

## 0.0.1 (24 November 2026)

First code skeleton.

### Added

- Class chain `setup_grid` → `setup_base` → `setup_pre` → `setup_io` → `setup_simulation`, structured as in pyPFC, and a placeholder `setup_mesh` for the planned finite element option.
- 2D and 3D grids with periodic or mirror boundary conditions per axis, and finite difference operators that honor them.
- `do_sdf()` with the methods 'EDT' (default), 'FMM' (scikit-fmm), 'FSM' (vectorized hyperplane fast sweeping) and 'Brute' (2D), with values at cell centers and boundaries on cell faces.
- Graph coloring of domains with a selectable separation (corner contacts count as neighbors), with mobile and immobile domains in separate fields, and dynamic recoloring (`do_recoloring()`) with a coalescence warning in `get_domain_map()`.
- Explicit time integration of curvature flow ('euler', 'rk2', 'rk3'), 'full' and 'laplacian' curvature forms, scalar or field valued interface mobility and interface energy (`interface_mobility`, `interface_energy`).
- `do_reinitialization()` with 'PDE' (second order with subcell resolution, du Chéné, Min and Gibou 2008), 'FSM', 'FMM' and 'Brute'.
- `do_interaction_correction()` with 'MBO' and 'Losasso', and source term corrections 'Lagrange' (Zhao et al. 1996) and 'Source' (Li and Bernacki 2025) with per domain weights, and void and overlap reporting.
- Interface energy and mobility as functions of the two domains and the normal, neighbor identification at junctions (`get_interface_neighbors()`), `do_property_update()`, domain orientations, misorientation angles (2D and cubic 3D), Read–Shockley energy and sigmoidal mobility, and the 'heterogeneous', 'gradient' and 'stiffness' (2D) formulations.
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
