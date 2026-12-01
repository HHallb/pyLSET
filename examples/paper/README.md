# Examples of the pyLSET paper

The scripts in this folder reproduce the examples of the paper *pyLSET: an open-source Python package for level set simulations*. Examples 4 and 7 are the notebooks `ex03_advection.ipynb` and `ex04_temperature.ipynb` in the folder above. Each script prints its results and writes them to `output/` in this folder. The times are for an Nvidia Quadro RTX 8000 GPU and four threads of an Intel Xeon W-2245 CPU.

| Paper | Script | Content | Time |
| --- | --- | --- | --- |
| Example 1 | `example1_shrink.py` | Shrinking circle and sphere with the curvature forms and reinitialization settings of Fig. 2 | minutes |
| Example 2 | `example2_triple_junction.py table` | Traveling triple junction, Table 1, for L = 64 and 128 | about 1 hour |
| | `example2_triple_junction.py intervals` | Junction speed against the interval between reinitializations | about 1 hour |
| | `example2_triple_junction.py gradient` | The 'Gradient' form with the MBO projection | 20 minutes |
| | `example2_junctions_3d.py lens` | Lens-shaped grain on a 256³ grid, Fig. 4(a) | 2.5 hours |
| | `example2_junctions_3d.py polycrystal` | Polycrystal with two grain types on a 96³ grid, Fig. 4(b, c). Add `--no-weights` or `--gamma 1` for the comparisons | 30 minutes |
| Example 3 | `example3_recrystallization.py site`, `rate`, `kjma`, `single` | Static recrystallization against KJMA, Fig. 5 | minutes |
| Example 4 | `../ex03_advection.ipynb` | Zalesak's disc, Fig. 6 | minutes |
| Example 5 | `example5_grain_growth_3d.py run`, `stats` | Grain growth with 32 042 grains on a 512³ grid, Figs. 7 and 8 | 15.5 hours |
| | `example5_grain_growth_3d.py scaling --N 256 --device GPU --dtype float32` | One row of Table 2 | minutes |
| Example 6 | `example6_geometry.py hole`, `disc`, `wire`, `contacts` | Grain growth around a hole, inside a disc and in a wire, Figs. 9 and 10 | 50 minutes, 50 minutes and 5.5 hours |
| Example 7 | `../ex04_temperature.ipynb` | Grain growth and recrystallization in temperature fields, Fig. 11 | minutes |

The scripts select the first GPU when one is available. Set the environment variable `PYLSET_DEVICE=CPU` to run on the CPU, which is practical for Examples 1 to 3 and for the scaling rows of Table 2 on small grids. The 512³ run of Example 5 needs a GPU with about 34 GiB of memory. It writes a checkpoint every 25 cycles and continues from it when started again.

The scripts were assembled from those used for the paper, with the same parameters, seeds and measurements. The contact angles of Example 6 were checked against the states of the paper runs. Because GPU reductions are not deterministic, reruns can differ from the paper in the last digits, and runs with random nucleation in Example 3 can differ in the number of nuclei.
