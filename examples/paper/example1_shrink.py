"""Example 1 of the paper: curvature-driven shrinkage of a circle and a sphere.

A circle of radius 16 on a 64^2 grid loses area at the rate dA/dt = -2 pi mu gamma, and a sphere of
radius 16 on a 64^3 grid follows R^2 = R0^2 - 4 mu gamma t. The rates are fitted until the area or
volume has dropped to 20 percent of its initial value and compared with the exact rates, for the full
and the Laplacian curvature forms and for reinitialization every 20 time steps or after every time step,
with the second-order 'PDE' method or the first-order 'FSM'.

    python example1_shrink.py

Prints one line per case and writes output/example1/results.json with the histories.
"""
import json
import os
import time

import numpy as np
import torch

from common import pylset, device_options, output_dir

R0 = 16.0


def run(ndim, curvature_form='Full', reinit_method='PDE', every_step=False, N=64):
    sim = pylset.setup_simulation([float(N)] * ndim, [N] * ndim, dtype_gpu=torch.float64,
                                  curvature_form=curvature_form, reinit_method=reinit_method,
                                  interface_mobility=1.0, interface_energy=1.0, **device_options())
    sim.set_phi(sim.do_sdf(sim.do_sphere_labels(R0)))
    size = sim.get_smooth_area if ndim == 2 else sim.get_smooth_volume
    t, s = [0.0], [float(size(sim.get_phi()[0]))]
    t0 = time.time()
    while True:
        sim.do_step_update()
        if every_step:
            sim.do_reinitialization()
        if sim.get_step() % 20 == 0:
            sim.do_reinitialization()
            sim.do_interaction_correction()
            sim.do_reinitialization()
            t.append(sim.get_time())
            s.append(float(size(sim.get_phi()[0])))
            if s[-1] < 0.1 * s[0]:
                break
    t, s = np.array(t), np.array(s)
    if ndim == 2:
        y, exact = s, -2.0 * np.pi
    else:
        y, exact = (3.0 * s / (4.0 * np.pi)) ** (2.0 / 3.0), -4.0
    keep = s >= 0.2 * s[0]
    rate = float(np.polyfit(t[keep], y[keep], 1)[0])
    return dict(ndim=ndim, curvature_form=curvature_form, reinit_method=reinit_method, every_step=every_step,
                dt=float(sim.get_dtime()), t=t.tolist(), size=s.tolist(), y=y.tolist(), rate=rate, exact=exact,
                error=rate / exact - 1.0, wall=round(time.time() - t0, 1))


def main():
    cases = [dict(ndim=2), dict(ndim=2, curvature_form='Laplacian'),
             dict(ndim=2, every_step=True), dict(ndim=2, curvature_form='Laplacian', every_step=True),
             dict(ndim=2, reinit_method='FSM'), dict(ndim=2, reinit_method='FSM', every_step=True),
             dict(ndim=3), dict(ndim=3, curvature_form='Laplacian')]
    out = []
    for c in cases:
        r = run(**c)
        print(json.dumps({k: v for k, v in r.items() if k not in ('t', 'size', 'y')}), flush=True)
        out.append(r)
    json.dump(out, open(os.path.join(output_dir('example1'), 'results.json'), 'w'))


if __name__ == '__main__':
    main()
