# pyLSET

pyLSET is a Python package for level set simulations of interface networks in 2D and 3D, with grain boundaries in polycrystals as the primary application. It runs on CPUs or GPUs through PyTorch, and its structure and conventions follow the phase field crystal package [pyPFC](https://github.com/HHallb/pyPFC).

!!! note "Status"
    pyLSET is in early development (version 0.0.1). The finite difference core, signed distance construction, second order reinitialization, interaction corrections by projection and by source terms, coloring with dynamic recoloring, immobile domains with a contact condition, interface energy and mobility as functions of the grain pair and normal, and HDF5 and VTK I/O are in place. Stored energy driving forces and the finite element option are planned.

## The level set representation

Every domain, for example a grain, a particle or a region bounded by a free surface, is represented by a level set function $\phi$. It is a signed distance function that is positive inside the domain, zero on its boundary and negative outside. Grain boundaries are the zero contours of these functions.

Isotropic interface motion with interface mobility $\mu$ and interface energy $\gamma$ follows

$$
\partial_t\phi = \mu\gamma\,|\nabla\phi|\,\nabla\cdot\frac{\nabla\phi}{|\nabla\phi|},
$$

which reduces to $\partial_t\phi = \mu\gamma\Delta\phi$ while $\phi$ is a signed distance function.

## A time step

A time step in pyLSET consists of three calls.

1. `do_step_update()` evolves all mobile level sets, every step.
2. Every 10 to 20 steps, `do_reinitialization()` restores the signed distance property, `do_interaction_correction()` removes voids and overlaps between neighboring level sets and `do_reinitialization()` is called again. With coloring, `do_recoloring()` and, with property functions, `do_property_update()` are called at the same interval.

## Further reading

- [Installation](installation.md)
- [Quick Start](quick_start.md)
- [Examples](examples.md)
- [API Reference](api/core.md)
