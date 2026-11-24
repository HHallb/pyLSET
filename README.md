# pyLSET: A Python Package for Level Set Simulations of Microstructure Evolution

pyLSET is a Python package for level set simulations of interface networks in 2D and 3D, with grain boundaries in polycrystals as the primary application. It runs on CPUs or GPUs through PyTorch, and its structure and conventions follow the phase field crystal package [pyPFC](https://github.com/HHallb/pyPFC).

> **Status.** Early development (version 0.0.1). The finite difference core, signed distance construction, reinitialization, interaction correction, coloring with recoloring, immobile domains and HDF5 and VTK I/O are in place and tested on CPU and GPU. Several planned features are listed below.

## Features

- Fixed Cartesian grids in 2D and 3D, with the dimensionality set by the input data.
- Periodic or mirror boundary conditions, set independently along each axis.
- One signed distance function `phi` per domain, positive inside, or optional coloring that stores domains that are not neighbors in shared fields to reduce memory use, with dynamic recoloring that prevents domains sharing a field from merging.
- Signed distance fields from pixel or voxel label arrays (for example grain maps from diffraction contrast tomography) with the methods 'EDT', 'FMM', 'FSM' and 'Brute'.
- Curvature driven evolution with explicit strong stability preserving Runge–Kutta schemes and an automatic time step, with interface mobility and interface energy given as constants or local fields.
- Reinitialization by the reinitialization equation with a subcell fix ('PDE'), fast sweeping ('FSM'), fast marching ('FMM') or exact distances to the extracted interface ('Brute').
- Interaction correction of voids and overlaps ('MBO' and 'Losasso').
- A flag per domain stating whether its level set is evolved or immobile, for free surfaces, particles or inclusions.
- CPU or GPU execution and selectable floating point precision.
- Output of grid data (`.vti`), interfaces (`.vtp`) and time series (`.pvd`) for ParaView, and a pyLSET HDF5 format.

## Planned

- Source term interaction corrections with a global Lagrange multiplier or per grain amplitudes, needed for heterogeneous interface energies.
- Anisotropic (misorientation and inclination dependent) interface energy and mobility, stored energy driving forces and contact conditions at immobile surfaces.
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
    sim.do_interaction_correction()
    if step % 20 == 0:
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
