![PyPI](https://img.shields.io/pypi/v/pylset)
![License](https://img.shields.io/github/license/HHallb/pyLSET)

![pyLSET logo](https://github.com/HHallb/pyLSET/raw/main/docs/images/pyLSET_logo_transparent.png)

# pyLSET: A Python Package for Level Set Simulations

![polycrystal](https://github.com/HHallb/pyLSET/raw/main/docs/images/pylset_3d_polycrystal.png)

pyLSET is a Python package for level set simulations of interface networks in 2D and 3D, with grain boundaries in polycrystals as the primary application. It runs on CPUs or GPUs through PyTorch.

## Features

- Fixed Cartesian grids in 2D and 3D, with the dimensionality set by the input data.
- Periodic or mirror boundary conditions, set independently along each axis.
- One signed distance function `phi` per domain, positive inside, or optional coloring that stores domains that are not neighbors in shared fields to reduce memory use, with dynamic recoloring that prevents domains sharing a field from merging.
- Signed distance fields from pixel or voxel label arrays (for example grain maps from diffraction contrast tomography) with the methods 'EDT', 'FMM', 'FSM' and 'Brute'.
- Curvature driven evolution with explicit strong stability preserving Runge–Kutta schemes and an automatic time step.
- Interface mobility and energy as constants, fields or functions of the two domains and the interface normal, with neighbor identification at junctions, misorientation utilities (Read–Shockley energy, sigmoidal mobility) and 'Heterogeneous', 'Gradient' and 'Stiffness' (inclination dependent, 2D) formulations.
- Reinitialization by a second order reinitialization equation with subcell resolution ('PDE'), fast sweeping ('FSM'), fast marching ('FMM') or exact distances to the extracted interface ('Brute').
- Interaction correction of voids and overlaps by projection ('MBO', 'Losasso') or by source terms ('Lagrange' with a global multiplier, 'Source' with per domain weights). With an energy function, the 'Source' weights near junctions follow from the local pair energies, which reproduces the equilibrium junction angles and the junction speed of unequal energies (see example 02).
- Stored energy per domain as an additional driving force, so that domains grow into neighbors with higher stored energy, as in recrystallization.
- Advection of the interfaces by a prescribed velocity field, given as arrays or as a function of position and time, with first order upwind, second order ENO or fifth order WENO differences (with the weights of Jiang and Peng or, by default, of Borges et al.).
- A flag per domain stating whether its level set is evolved or immobile, for free surfaces, particles or inclusions, with a Neumann contact condition (zero normal derivative, so that interfaces meet immobile surfaces at 90 degrees) or a Dirichlet contact condition (interfaces pinned where they meet immobile surfaces).
- CPU or GPU execution and selectable floating point precision.
- Output of grid data (`.vti`), interfaces (`.vtp`) and time series (`.pvd`) for ParaView, and a pyLSET HDF5 format.

## Planned

- Validation of junctions with unequal energies in 3D and in polycrystals, inclination dependence in 3D and contact angles other than 90 degrees.
- A semi implicit or spectral option for curvature flow.
- Sparse storage for large 3D data sets.
- A finite element discretization (`pylset_mesh.py`).

## Installation

From the repository folder:

```bash
pip install -e .
```

Optional dependencies are installed with `pip install -e ".[fmm]"` (scikit-fmm for the 'FMM' method), `".[edt]"` (a faster multilabel EDT), `".[mesh]"` (Gmsh for `mesh_domain()`), `".[test]"` and `".[docs]"`.

## Quick start

```python
import pylset

sim = pylset.setup_simulation([128.0, 128.0], [128, 128], device_type='CPU', use_coloring=True)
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

## References

Further details on level set modeling and example applications can be found in:

- [E. Jacobsson, H. Hallberg, J. Hektor and M. Ristinmaa, **Modelling diffusive phase transformations in multiphase systems using the Voronoi implicit interface method**, *Modelling and Simulation in Materials Science and Engineering*, 33(2):025006, 2025](https://doi.org/10.1088/1361-651X/ada818)
- [E. Jacobsson, H. Hallberg, J. Hektor, S. Iyengar and M. Ristinmaa, **A level set approach to modeling diffusional phase transformations under finite strains with application to the formation of Cu6Sn5**, *Computational Materials Science*, 244:113284, 2024](https://doi.org/10.1016/j.commatsci.2024.113284)
- [H. Hallberg and Vasily V. Bulatov, **Modeling of grain growth under fully anisotropic grain boundary energy**, *Modelling and Simulation in Materials Science and Engineering*, 27(4):045002, 2019](https://doi.org/10.1088/1361-651X/ab0c6c)
- [H. Hallberg, F. Adamski, S. Baïz and O. Castelnau, **Microstructure and property modifications of cold rolled IF steel by local laser annealing**, *Metallurgical and Materials Transactions A*, 48(10):4786-4802, 2017.](https://doi.org/10.1007/s11661-017-4210-y)
- [H. Hallberg and P.A.T. Olsson, **Investigation of microstructure evolution during self-annealing in thin Cu films by combining mesoscale level set and ab-initio modeling**, *Journal of the Mechanics and Physics of Solids*, 90:160-178, 2016](https://doi.org/10.1016/j.jmps.2016.02.026)
- [H. Hallberg and Y. Zhu, **Stability of grain boundary texture during isothermal grain growth in UO2 considering anisotropic grain boundary properties**, *Journal of Nuclear Materials*, 465:664-673, 2015](https://doi.org/10.1016/j.jnucmat.2015.06.052)
- [H. Hallberg, **Influence of anisotropic grain boundary properties on the evolution of grain boundary character distribution during grain growth - A 2D level set study**, *Modelling and Simulation in Materials Science and Engineering*, 22(8):085005, 2014](https://doi.org/10.1088/0965-0393/22/8/085005)
- [H. Hallberg, **A modified level set approach to 2D modeling of dynamic recrystallization**, *Modelling and Simulation in Materials Science and Engineering*, 21(8):085012, 2013](https://doi.org/10.1088/0965-0393/21/8/085012)
