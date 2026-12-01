![pyLSET logo](images/pyLSET_logo_transparent.png)

# A Python Package for Level Set Simulations

![polycrystal](images/pylset_3d_polycrystal.png)

# Overview

pyLSET is a Python package for level set simulations of interface networks in 2D and 3D, with grain boundaries in polycrystals as the primary application. pyLSET runs on CPUs or GPUs through PyTorch. pyLSET is the level set sibling of the Python-based phase field crystal code [pyPFC](https://github.com/HHallb/pyPFC).

## The level set representation

Every domain, for example a grain, a particle or a region bounded by a free surface, is represented by a level set function $\phi$. It is a signed distance function that is positive inside the domain, zero on its boundary and negative outside. Interfaces, such as grain boundaries, are the zero contours of these functions.

Isotropic interface motion with interface mobility $\mu$ and interface energy $\gamma$ follows

$$
\partial_t\phi = \mu\gamma\,|\nabla\phi|\,\nabla\cdot\frac{\nabla\phi}{|\nabla\phi|},
$$

which reduces to $\partial_t\phi = \mu\gamma\Delta\phi$ while $\phi$ is a signed distance function.

## Setting up the geometry

The level sets are built by `do_sdf()` from a label array with one domain ID per grid point, for example a Voronoi tessellation or a grain map from tomography. Domains of a known shape, such as particles or parts from a CAD program, can instead be read from STL, VTK, Gmsh and CAD files with `load_surface()`. `do_surface_sdf()` then computes the exact signed distance to the surface, which `do_sdf()` uses in place of the distance found from the labels. This matters mainly for immobile domains that carry a condition of a scalar field on their surface. See the [Quick Start](quick_start.md) and [Geometry from Surface Files](api/core.md#geometry-from-surface-files).

## A time step

A time step in pyLSET consists of two parts.

1. `do_step_update()` evolves all mobile level sets, every step.
2. At intervals chosen by the user, typically every 10th or 20th step, `do_reinitialization()` restores the signed distance property, `do_interaction_correction()` removes voids and overlaps between neighboring level sets and `do_reinitialization()` is called again. With coloring, `do_recoloring()` and, with property functions, `do_property_update()` are called at the same interval.

## Further reading

- [Installation](installation.md)
- [Quick Start](quick_start.md)
- [Examples](examples.md)
- [API Reference](api/core.md)

## References

Further details on level set modeling and example applications can be found in:

- [E. Jacobsson, H. Hallberg, J. Hektor and M. Ristinmaa, **Modelling diffusive phase transformations in multiphase systems using the Voronoi implicit interface method**, *Modelling and Simulation in Materials Science and Engineering*, 33(2):025006, 2025](https://doi.org/10.1088/1361-651X/ada818)
- [E. Jacobsson, H. Hallberg, J. Hektor, S. Iyengar and M. Ristinmaa, **A level set approach to modeling diffusional phase transformations under finite strains with application to the formation of Cu6Sn5**, *Computational Materials Science*, 244:113284, 2024](https://doi.org/10.1016/j.commatsci.2024.113284)
- [H. Hallberg and Vasily V. Bulatov, **Modeling of grain growth under fully anisotropic grain boundary energy**, *Modelling and Simulation in Materials Science and Engineering*, 27(4):045002, 2019](https://doi.org/10.1088/1361-651X/ab0c6c)
- [H. Hallberg, F. Adamski, S. Baïz and O. Castelnau, **Microstructure and property modifications of cold rolled IF steel by local laser annealing**, *Metallurgical and Materials Transactions A*, 48(10):4786-4802, 2017.](https://doi.org/10.1007/s11661-017-4210-y)
- [H. Hallberg and P.A.T. Olsson, **Investigation of microstructure evolution during self-annealing in thin Cu films by combining mesoscale level set and ab-initio modeling**, *Journal of the Mechanics and Physics of Solids*, 90:160-178, 2016](https://doi.org/10.1016/j.jmps.2016.02.026)
- [H. Hallberg and Y. Zhu, **Stability of grain boundary texture during isothermal grain growth in UO2 considering anisotropic grain boundary properties**, *Journal of Nuclear Materials*, 465:664-673, 2015](https://doi.org/10.1016/j.jnucmat.2015.06.052)
- [ H. Hallberg, **Influence of anisotropic grain boundary properties on the evolution of grain boundary character distribution during grain growth - A 2D level set study**, *Modelling and Simulation in Materials Science and Engineering*, 22(8):085005, 2014](https://doi.org/10.1088/0965-0393/22/8/085005)
- [H. Hallberg, **A modified level set approach to 2D modeling of dynamic recrystallization**, *Modelling and Simulation in Materials Science and Engineering*, 21(8):085012, 2013](https://doi.org/10.1088/0965-0393/21/8/085012)
