# pyLSET

pyLSET is a Python package for level set simulations of interface networks in 2D and 3D, with grain boundaries in polycrystals as the primary application. It runs on CPUs or GPUs through PyTorch, and its structure and conventions follow the phase field crystal package [pyPFC](https://github.com/HHallb/pyPFC).

!!! note "Status"
    pyLSET is in early development (version 0.0.1). The finite difference core, signed distance construction, reinitialization, interaction correction, coloring with dynamic recoloring, immobile domains and HDF5 and VTK I/O are in place. Anisotropic interface properties, source term interaction corrections and the finite element option are planned.

## The level set representation

Every domain, for example a grain, a particle or a region bounded by a free surface, is represented by a level set function $\phi$. It is a signed distance function that is positive inside the domain, zero on its boundary and negative outside. Grain boundaries are the zero contours of these functions.

Isotropic interface motion with interface mobility $\mu$ and interface energy $\gamma$ follows

$$
\partial_t\phi = \mu\gamma\,|\nabla\phi|\,\nabla\cdot\frac{\nabla\phi}{|\nabla\phi|},
$$

which reduces to $\partial_t\phi = \mu\gamma\Delta\phi$ while $\phi$ is a signed distance function.

## A time step

A time step in pyLSET consists of three calls.

1. `do_step_update()` evolves all mobile level sets.
2. `do_interaction_correction()` removes voids and overlaps between neighboring level sets.
3. `do_reinitialization()` restores the signed distance property, typically every 10 to 20 steps. With coloring, `do_recoloring()` is called at the same interval.

## Further reading

- [Installation](installation.md)
- [Quick Start](quick_start.md)
- [Examples](examples.md)
- [API Reference](api/core.md)
