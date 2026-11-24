# Quick Start

The following script generates a 2D Voronoi polycrystal, builds signed distance fields for its grains and evolves it by curvature driven grain growth.

```python
import pylset

# Simulation object, 2D since ndiv has two entries
sim = pylset.setup_simulation([128.0, 128.0], [128, 128],
                              device_type='cpu', bc_x='Periodic', bc_y='Mirror',
                              use_coloring=True)

# Label array with one grain ID per pixel, for example a grain map from experiments
labels = sim.do_voronoi_labels(60, seed=7)

# Signed distance fields, one per field (several grains per field with coloring)
phi = sim.do_sdf(labels, method='EDT')
sim.set_phi(phi)

# Time stepping
for step in range(1, 2001):
    sim.do_step_update()
    sim.do_interaction_correction()
    if step % 20 == 0:
        sim.do_reinitialization()
        sim.do_recoloring()          # keeps grains sharing a field from merging

# Output for ParaView and in HDF5 format
sim.write_vtk_image('grains', [sim.get_phi_max(), sim.get_domain_map()], ['phi_max', 'grain_id'])
sim.write_vtk_interfaces('grain_boundaries')
sim.save_hdf5('grains')
```

Domains whose level sets should not evolve, such as particles or free surfaces, are given with `immobile_ids` in `do_sdf()`.
