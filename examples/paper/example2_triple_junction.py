"""Example 2 of the paper: a traveling triple junction with unequal interface energies (2D).

Grain 1 fills the upper part of a domain of width L and height 1.25 L, and grains 2 and 3 the lower
part, separated by a vertical boundary with the energy 1/beta. The two curved boundaries have the
energy 1, so that the energy ratio is beta. With mirror boundaries the configuration becomes a
traveling wave (Garcke et al. 1999) with the dihedral angle chi = 2 arccos(1/(2 beta)) and the junction
speed v = (pi - chi)/L for unit mobility. The grid spacing is 1, so L = 128 is equivalent to the domain
of width 64 on a grid refined by a factor of two.

The angle is evaluated from the boundary tangents, fitted by a parabola between 3 and 12 grid spacings
from the junction and extrapolated to it, and from the junction speed fitted over the second half of
the run, chi_v = pi - v L.

    python example2_triple_junction.py table               # Table 1, L = 64 and 128
    python example2_triple_junction.py table --L 64        # one width only
    python example2_triple_junction.py intervals --beta 2  # junction speed against the update interval
    python example2_triple_junction.py gradient            # the 'Gradient' form with the MBO projection

Results are printed as one JSON line per run and appended to output/example2/<mode>.jsonl.
"""
import argparse
import json
import os
import time

import numpy as np
from skimage.measure import find_contours

from common import pylset, device_options, output_dir

BETAS = (0.6, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)


def exact_angle(beta):
    return 2.0 * np.arccos(1.0 / (2.0 * beta))


def junction_height(sim, L):
    """Height where grain 1 meets the larger of grains 2 and 3 on the vertical center line."""
    phi = sim.get_phi()
    col = (phi[0] - np.maximum(phi[1], phi[2]))[L // 2]
    i = np.flatnonzero((col[:-1] <= 0) & (col[1:] > 0))[-1]
    return i + 0.5 - col[i] / (col[i + 1] - col[i])


def tangent_angle(sim, L, yj):
    """Dihedral angle in grain 1 from a parabola fitted to the boundary 1|2 between 3 and 12 grid
    spacings from the junction and extrapolated to the vertical symmetry line."""
    phi = sim.get_phi()
    pts = np.concatenate(find_contours(phi[0] - phi[1], 0.0)) + 0.5
    rel = pts - np.array([L / 2.0, yj])
    r = np.linalg.norm(rel, axis=1)
    q = rel[(r > 3.0) & (r < 12.0) & (rel[:, 0] < 0.0)]
    u = np.mean(q / np.linalg.norm(q, axis=1)[:, None], axis=0)
    u /= np.linalg.norm(u)
    w = np.array([-u[1], u[0]])
    c0, c1, c2 = np.polynomial.polynomial.polyfit(q @ u, q @ w, 2)
    roots = np.roots([c2 * w[0], u[0] + c1 * w[0], c0 * w[0]])
    roots = roots[np.isreal(roots)].real
    s0 = roots[np.argmin(np.abs(roots))] if roots.size else 0.0
    d = u + (c1 + 2.0 * c2 * s0) * w
    d /= np.linalg.norm(d)
    return 2.0 * np.arccos(np.clip(d[1], -1.0, 1.0))


def run(beta, L=64, interval=20, correction_method='Source', anisotropy_form='Heterogeneous', cfl=0.5, **options):
    H = int(1.25 * L)
    energy = lambda a, b, n: np.where(np.minimum(a, b) == 2, 1.0 / beta, 1.0)
    sim = pylset.setup_simulation([float(L), float(H)], [L, H], bc_x='Mirror', bc_y='Mirror', band_width=6.0,
                                  interface_energy=energy, correction_method=correction_method,
                                  anisotropy_form=anisotropy_form, cfl=cfl, **options, **device_options())
    x, y = sim.get_meshgrid()
    sim.set_phi(sim.do_sdf(np.where(y > 0.75 * H, 1, np.where(x < L / 2, 2, 3))))
    t_end = 0.25 * L * L
    mbo = correction_method.upper() in ('MBO', 'LOSASSO')
    hist, t_next, t0 = [], 0.0, time.time()
    while sim.get_time() < t_end:
        sim.do_step_update()
        if sim.get_step() % interval == 0:
            if mbo:
                sim.do_reinitialization()
                sim.do_interaction_correction()
            sim.do_reinitialization()
            sim.do_property_update()
        if sim.get_time() >= t_next:
            t_next += t_end / 100.0
            yj = junction_height(sim, L)
            hist.append((sim.get_time(), yj, tangent_angle(sim, L, yj)))
    hist = np.array(hist)
    late = hist[hist[:, 0] > 0.5 * t_end]
    v = -np.polyfit(late[:, 0], late[:, 1], 1)[0]
    chi = exact_angle(beta)
    return dict(beta=beta, L=L, interval=interval, correction=correction_method, form=anisotropy_form,
                dt=round(sim.get_dtime(), 5), chi_exact=round(np.degrees(chi), 2),
                chi_tangent=round(float(np.degrees(np.mean(late[:, 2]))), 2),
                chi_speed=round(float(np.degrees(np.pi - v * L)), 2),
                v_ratio=round(float(v / ((np.pi - chi) / L)), 4), wall=round(time.time() - t0, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('table', 'intervals', 'gradient'))
    p.add_argument('--L', type=int, nargs='+', default=None, help='domain widths (default 64 and 128 for the table)')
    p.add_argument('--beta', type=float, nargs='+', default=None, help='energy ratios')
    args = p.parse_args()
    out = open(os.path.join(output_dir('example2'), f'{args.mode}.jsonl'), 'a')
    if args.mode == 'table':
        runs = [dict(beta=b, L=L) for L in (args.L or (64, 128)) for b in (args.beta or BETAS)]
    elif args.mode == 'intervals':
        runs = [dict(beta=b, L=L, interval=m) for L in (args.L or (64,)) for b in (args.beta or (1.0, 2.0))
                for m in (2, 5, 10, 20, 40, 80)]
    else:
        runs = [dict(beta=b, L=L, correction_method='MBO', anisotropy_form='Gradient')
                for L in (args.L or (64,)) for b in (args.beta or (0.6, 2.0, 3.0, 5.0))]
    for kw in runs:
        rec = run(**kw)
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + '\n')
        out.flush()


if __name__ == '__main__':
    main()
