# pyLSET: A Python Package for Level Set Simulations of Microstructure Evolution

pyLSET is a Python package for level set simulations of interface networks in 2D and 3D, with grain boundaries in polycrystals as the primary application. It runs on CPUs or GPUs through PyTorch, and its structure and conventions follow the phase field crystal package [pyPFC](https://github.com/HHallb/pyPFC).

> **Status.** Early development (version 0.0.1). The finite difference core, signed distance construction, reinitialization, interaction correction, coloring with recoloring, immobile domains and HDF5 and VTK I/O are in place and tested on CPU and GPU. Several planned features are listed below.

## Features

- Fixed Cartesian grids in 2D and 3D, with the dimensionality set by the input data.
- Periodic or mirror boundary conditions, set independently along each axis.
- One signed distance function `phi` per domain, positive inside, or optional coloring that stores domains that are not neighbors in shared fields to reduce memory use, with dynamic recoloring that prevents domains sharing a field from merging.
- Signed distance fields from pixel or voxel label arrays (for example grain maps from diffraction contrast tomography) with the methods 'EDT', 'FMM', 'FSM' and 'Brute'.
- Curvature driven evolution with explicit strong stability preserving Runge–Kutta schemes and an automatic time step.
- Interface mobility and energy as constants, fields or functions of the two domains and the interface normal, with neighbor identification at junctions, misorientation utilities (Read–Shockley energy, sigmoidal mobility) and 'heterogeneous', 'gradient' and 'stiffness' (inclination dependent, 2D) formulations.
- Reinitialization by a second order reinitialization equation with subcell resolution ('PDE'), fast sweeping ('FSM'), fast marching ('FMM') or exact distances to the extracted interface ('Brute').
- Interaction correction of voids and overlaps by projection ('MBO', 'Losasso') or by source terms ('Lagrange' with a global multiplier, 'Source' with per domain weights). With an energy function, the 'Source' weights near junctions follow from the local pair energies, which reproduces the equilibrium junction angles and the junction speed of unequal energies (see example 02).
- A flag per domain stating whether its level set is evolved or immobile, for free surfaces, particles or inclusions, with a zero flux (90 degree) contact condition where interfaces meet immobile surfaces.
- CPU or GPU execution and selectable floating point precision.
- Output of grid data (`.vti`), interfaces (`.vtp`) and time series (`.pvd`) for ParaView, and a pyLSET HDF5 format.

## Planned

- Validation of junctions with unequal energies in 3D and in polycrystals, inclination dependence in 3D and contact angles other than 90 degrees.
- Stored energy driving forces.
- A semi implicit or spectral option for curvature flow.
- Sparse storage for large 3D data sets.
- A finite element discretization (`pylset_mesh.py`).

## Installation

From the repository folder:

```bash
pip install -e .
```

Optional dependencies are installed with `pip install -e ".[fmm]"` (scikit-fmm for the 'FMM' method), `".[edt]"` (a faster multilabel EDT), `".[test]"` and `".[docs]"`.

## Quick start

```python
import pylset

sim = pylset.setup_simulation([128.0, 128.0], [128, 128], device_type='cpu', use_coloring=True)
labels = sim.do_voronoi_labels(60, seed=7)   # or a grain map from experiments
sim.set_phi(sim.do_sdf(labels))

for step in range(1, 2001):
    sim.do_step_update()
    if step % 20 == 0:
        sim.do_reinitialization()
        sim.do_interaction_correction()
        sim.do_reinitialization()
        sim.do_recoloring()

sim.write_vtk_image('grains', [sim.get_phi_max(), sim.get_domain_map()], ['phi_max', 'grain_id'])
sim.write_vtk_interfaces('grain_boundaries')
```

See `examples/` for Jupyter notebooks and `docs/` for the documentation, which is built with `mkdocs serve`.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests run on the CPU by default. Set `PYLSET_TEST_DEVICE=gpu:1` to run them on GPU 1 and `PYLSET_TEST_DTYPE=float32` for single precision.

## License

pyLSET is distributed under the GNU General Public License v3.0 or later. See `LICENSE`.
