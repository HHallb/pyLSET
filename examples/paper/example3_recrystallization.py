"""Example 3 of the paper: static recrystallization in 2D.

A periodic square of 512^2 grid points holds a deformed Voronoi polycrystal of 200 grains with the
stored energy E = 0.5. Nuclei of radius 5, free of stored energy, are added by add_domain(), either all
60 at t = 0 ('site') or at the constant rate 2.4e-6 per unit area and time, where they lie entirely in
deformed grains ('rate'). The recrystallized fraction X is compared with KJMA theory using the exact
growth law of an isolated nucleus, dR/dt = mu (E - gamma/R).

    python example3_recrystallization.py site      # about 1.5 minutes on a GPU
    python example3_recrystallization.py rate
    python example3_recrystallization.py kjma      # Avrami exponents and times of X = 0.5, from both runs
    python example3_recrystallization.py single    # one nucleus in a uniform matrix and in a polycrystal

The runs write output/example3_<case>/stats.jsonl and HDF5 states at X = 0.1, 0.3, 0.5, 0.7 and 0.9.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.integrate import solve_ivp

from common import pylset, device_options, output_dir

N, GRAINS, E, R0 = 512, 200, 0.5, 5.0
N_SITE = 60            # nuclei of the site saturation case
RATE = 2.4e-6          # nucleation rate per area and time of the constant rate case
CYCLE = 20
FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)


def setup(seed=1):
    sim = pylset.setup_simulation([float(N)] * 2, [N] * 2, dtype_gpu=torch.float64, use_coloring=True,
                                  **device_options())
    sim.set_phi(sim.do_sdf(sim.do_voronoi_labels(GRAINS, seed=seed)))
    sim.set_stored_energy({int(d): E for d in sim.get_domain_ids()})
    return sim


def random_centers(rng, n, existing=()):
    """n random centers with no two discs of radius R0 overlapping, also against the given centers."""
    out = list(existing)
    k0 = len(out)
    while len(out) < k0 + n:
        c = rng.uniform(0.0, N, size=2)
        d = np.array(out) - c if out else np.zeros((0, 2))
        d -= N * np.round(d / N)
        if not out or np.min(np.hypot(d[:, 0], d[:, 1])) >= 2.0 * R0:
            out.append(c)
    return np.array(out[k0:])


def in_deformed(sim, dm, c, n_def):
    """True if the whole disc of radius R0 at c lies in deformed grains."""
    r = int(np.ceil(R0)) + 1
    i = (np.arange(int(c[0]) - r, int(c[0]) + r + 1)) % N
    j = (np.arange(int(c[1]) - r, int(c[1]) + r + 1)) % N
    x = (np.arange(int(c[0]) - r, int(c[0]) + r + 1) + 0.5 - c[0])[:, None]
    y = (np.arange(int(c[1]) - r, int(c[1]) + r + 1) + 0.5 - c[1])[None, :]
    sub = dm[np.ix_(i, j)][np.hypot(x, y) <= R0 + 1.0]
    return bool(np.all((sub >= 1) & (sub <= n_def)))


def run(case, seed=1):
    out = output_dir(f'example3_{case}')
    rng = np.random.default_rng(seed + 10)
    t0 = time.time()
    sim = setup(seed)
    n_def = int(sim.get_domain_ids().max())
    rx_ids = []
    if case == 'site':
        rx_ids += sim.add_domain(random_centers(rng, N_SITE), R0).tolist()
    sim.do_property_update()
    stats = open(os.path.join(out, 'stats.jsonl'), 'w')
    done, attempts, rejected = [], 0, 0
    print(f'{case}: {n_def} deformed grains, {len(rx_ids)} nuclei, {sim.get_phi().shape[0]} fields, setup {time.time() - t0:.0f} s', flush=True)
    t0 = time.time()
    while True:
        dm = sim.get_domain_map()
        cnt = np.bincount(dm.ravel() + 1, minlength=n_def + 2 + len(rx_ids))[1:]
        area_rx = float(cnt[n_def + 1:].sum())
        X = area_rx / float(N * N)
        rec = dict(time=round(sim.get_time(), 4), step=sim.get_step(), X=X, nuclei=len(rx_ids),
                   rx_grains=int(np.count_nonzero(cnt[n_def + 1:])), deformed_grains=int(np.count_nonzero(cnt[1:n_def + 1])),
                   void=float(np.mean(dm < 0)), fields=int(sim.get_phi().shape[0]), attempts=attempts, rejected=rejected,
                   wall=round(time.time() - t0, 1))
        stats.write(json.dumps(rec) + '\n'); stats.flush()
        for f in FRACTIONS:
            if X >= f and f not in done:
                sim.save_hdf5(os.path.join(out, f'state_{len(done):02d}'), fields={'domain_map': dm.astype(np.int32)},
                              user_data={'X': X, 'n_def': n_def})
                done.append(f)
                print(json.dumps(rec), flush=True)
        if X >= 0.995 or sim.get_time() > 2000.0:
            sim.save_hdf5(os.path.join(out, 'state_final'), fields={'domain_map': dm.astype(np.int32)},
                          user_data={'X': X, 'n_def': n_def})
            print('final', json.dumps(rec), flush=True)
            break
        t_start = sim.get_time()
        for _ in range(CYCLE):
            sim.do_step_update()
        sim.do_recoloring(reinitialize=False)
        sim.do_reinitialization()
        sim.do_interaction_correction()
        sim.do_reinitialization()
        if case == 'rate':
            # Poisson number of attempts over the whole area, kept only where the nucleus falls in deformed grains
            n_try = rng.poisson(RATE * N * N * (sim.get_time() - t_start))
            if n_try:
                dm = sim.get_domain_map()
                cand = random_centers(rng, n_try)
                ok = [c for c in cand if in_deformed(sim, dm, c, n_def)]
                attempts += n_try
                rejected += n_try - len(ok)
                if ok:
                    rx_ids += sim.add_domain(np.array(ok), R0).tolist()
        sim.do_property_update()


def growth_radius(t):
    """Radius of an isolated nucleus, dR/dt = mu (E - gamma/R) with mu = gamma = 1."""
    t = np.atleast_1d(t)
    sol = solve_ivp(lambda _, y: [E - 1.0 / y[0]], [0.0, float(t.max())], [R0], dense_output=True, rtol=1e-9)
    return sol.sol(t)[0]


def stats(case):
    r = [json.loads(line) for line in open(os.path.join(output_dir(f'example3_{case}'), 'stats.jsonl'))]
    return np.array([x['time'] for x in r]), np.array([x['X'] for x in r]), r


def kjma(case, t):
    """KJMA fraction with the exact growth law of an isolated nucleus. The site saturation case uses its N_SITE
    nuclei at t = 0. The constant rate case uses the nuclei that formed in the run, each counted 1/(1 - X) times,
    which gives the nucleation rate per untransformed area that KJMA assumes."""
    t = np.atleast_1d(t).astype(float)
    if case == 'site':
        x_ext = N_SITE / N ** 2 * np.pi * growth_radius(t) ** 2
    else:
        ts, X, r = stats('rate')
        n = np.array([x['nuclei'] for x in r])
        w = np.diff(n, prepend=0) / np.maximum(1.0 - X, 1.0e-3)
        x_ext = np.zeros_like(t)
        for ti, wi in zip(ts, w):
            m = t > ti
            if wi > 0 and m.any():
                x_ext[m] += wi / N ** 2 * np.pi * growth_radius(t[m] - ti) ** 2
    return 1.0 - np.exp(-x_ext)


def compare_kjma():
    """Avrami exponents fitted for 0.05 < X < 0.95 and times of X = 0.5, simulation against KJMA."""
    for case in ('site', 'rate'):
        t, X, r = stats(case)
        tt = np.linspace(0.0, t.max(), 600)
        xk = kjma(case, tt)
        sel = (X > 0.05) & (X < 0.95) & (t > 0)
        n_sim = np.polyfit(np.log(t[sel]), np.log(-np.log(1.0 - X[sel])), 1)[0]
        ok = (xk > 0.05) & (xk < 0.95) & (tt > 0)
        n_kjma = np.polyfit(np.log(tt[ok]), np.log(-np.log(1.0 - xk[ok])), 1)[0]
        print(json.dumps(dict(case=case, avrami_sim=round(float(n_sim), 2), avrami_kjma=round(float(n_kjma), 2),
                              t_half_sim=round(float(np.interp(0.5, X, t)), 1), t_half_kjma=round(float(np.interp(0.5, xk, tt)), 1),
                              t_end=r[-1]['time'], steps=r[-1]['step'], X_end=round(r[-1]['X'], 3),
                              nuclei=r[-1]['nuclei'], attempts=r[-1]['attempts'], fields=r[-1]['fields'])))


def single(N1=256):
    """Radius of one nucleus in a uniform matrix and in a deformed polycrystal of 50 grains, against the
    growth law of an isolated nucleus."""
    for poly in (False, True):
        sim = pylset.setup_simulation([float(N1)] * 2, [N1] * 2, dtype_gpu=torch.float64, use_coloring=True,
                                      **device_options())
        labels = sim.do_voronoi_labels(50, seed=4) if poly else np.ones((N1, N1), dtype=np.int32)
        sim.set_phi(sim.do_sdf(labels))
        sim.set_stored_energy({int(d): E for d in sim.get_domain_ids()})
        d = int(sim.add_domain([N1 / 2, N1 / 2], R0)[0])
        sim.do_property_update()
        out = []
        while sim.get_time() < 120:
            for _ in range(CYCLE):
                sim.do_step_update()
            sim.do_recoloring(reinitialize=False)
            sim.do_reinitialization()
            sim.do_interaction_correction()
            sim.do_reinitialization()
            sim.do_property_update()
            out.append((sim.get_time(), np.sqrt(sim.get_domain_volumes()[d] / np.pi)))
        t, r = np.array(out).T
        exact = growth_radius(t)
        print(json.dumps(dict(matrix='polycrystal' if poly else 'uniform', t=round(float(t[-1]), 1),
                              R=round(float(r[-1]), 2), R_exact=round(float(exact[-1]), 2),
                              max_deviation=round(float(np.max(np.abs(r - exact))), 2))))


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode in ('site', 'rate'):
        run(mode)
    elif mode == 'kjma':
        compare_kjma()
    elif mode == 'single':
        single()
    else:
        print(__doc__)
