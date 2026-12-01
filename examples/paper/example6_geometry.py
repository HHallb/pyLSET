"""Example 6 of the paper: grain growth in non-rectangular geometries.

hole   A periodic square of 512^2 grid points with 523 grains around an immobile disc of radius 60.
disc   405 grains inside a disc of radius 240 in a square of 512^2 grid points, with the outside immobile.
wire   987 grains inside a cylinder of radius 40 along the periodic z axis of a 96 x 96 x 288 grid.

The immobile region gets the exact signed distance to the circle or cylinder through `exact_sdf` of
do_sdf(), and the Neumann contact condition makes the grain boundaries meet its surface at 90 degrees.
Each case runs in double precision until 10 percent of the initial grains remain, with recoloring,
reinitialization and correction every 20 time steps.

    python example6_geometry.py hole        # about 50 minutes on a GPU
    python example6_geometry.py disc        # about 50 minutes
    python example6_geometry.py wire        # about 5.5 hours
    python example6_geometry.py contacts    # contact angles of the final states, after the three runs

The runs write output/example6_<case>/stats.jsonl and HDF5 states at 100, 50, 20 and 10 percent of the
initial grains (state_00.h5 to state_03.h5). The contact angle is measured on the zero contours of the
grains, by fitting a line to each grain boundary between 2 and 6 grid spacings from the immobile surface
and comparing it with the normal of the circle. For the wire, 24 cross sections are used. Since a
boundary that meets the cylinder at 90 degrees contains the surface normal, its trace in a cross section
also meets the circle at 90 degrees.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from skimage.measure import find_contours

from common import pylset, device_options, output_dir

CASES = {'hole': dict(R=60.0), 'disc': dict(R=240.0), 'wire': dict(R=40.0)}


def setup(case, seed=1):
    common = dict(dtype_gpu=torch.float64, use_coloring=True, contact_condition='Neumann', **device_options())
    if case == 'hole':
        N, D, R = 512, 25.0, 60.0
        sim = pylset.setup_simulation([float(N)] * 2, [N] * 2, **common)
        x, y = sim.get_meshgrid()
        sdf_imm = R - np.sqrt((x - N / 2) ** 2 + (y - N / 2) ** 2)
        immobile = sdf_imm > 0
        n = int(round((N * N - np.pi * R ** 2) / (np.pi / 4 * D ** 2)))
    elif case == 'disc':
        N, D, R = 512, 25.0, 240.0
        sim = pylset.setup_simulation([float(N)] * 2, [N] * 2, bc_x='Mirror', bc_y='Mirror', **common)
        x, y = sim.get_meshgrid()
        sdf_imm = np.sqrt((x - N / 2) ** 2 + (y - N / 2) ** 2) - R
        immobile = sdf_imm >= 0
        n = int(round(np.pi * R ** 2 / (np.pi / 4 * D ** 2)))
    elif case == 'wire':
        N, L, D, R = 96, 288, 16.0, 40.0
        sim = pylset.setup_simulation([float(N), float(N), float(L)], [N, N, L], bc_x='Mirror', bc_y='Mirror', **common)
        x, y, z = sim.get_meshgrid()
        sdf_imm = np.sqrt((x - N / 2) ** 2 + (y - N / 2) ** 2) - R
        immobile = sdf_imm >= 0
        n = int(round(np.pi * R ** 2 * L / (np.pi / 6 * D ** 3)))
    else:
        raise ValueError(case)
    # Voronoi grains in the mobile region: more seeds over the whole grid, keeping the labels seen in the region
    labels = sim.do_voronoi_labels(int(round(n / (1.0 - immobile.mean()))), seed=seed).astype(np.int64)
    labels[immobile] = 0
    ids = np.unique(labels[labels > 0])
    lut = np.zeros(labels.max() + 1, dtype=np.int64)
    lut[ids] = np.arange(1, ids.size + 1)
    labels = lut[labels]
    imm_id = ids.size + 1
    labels[immobile] = imm_id
    sim.set_phi(sim.do_sdf(labels, immobile_ids=[imm_id], exact_sdf={imm_id: sdf_imm}))
    return sim, imm_id


def run(case, cycle=20, fractions=(1.0, 0.5, 0.2, 0.1), min_fraction=0.1):
    out = output_dir(f'example6_{case}')
    t0 = time.time()
    sim, imm_id = setup(case)
    grains0 = int(imm_id - 1)
    cell = float(np.prod(sim.get_ddiv()))
    print(f'{case}: {grains0} grains, {int(np.max(sim.get_domain_field())) + 1} fields, setup {time.time() - t0:.0f} s',
          flush=True)
    done = []
    stats = open(os.path.join(out, 'stats.jsonl'), 'w')
    t0 = time.time()
    while True:
        dm = sim.get_domain_map()
        counts = np.bincount(dm.ravel() + 1, minlength=imm_id + 2)[1:]
        mobile_ids = np.flatnonzero(counts[:imm_id])
        mobile_ids = mobile_ids[mobile_ids > 0]
        rec = dict(time=round(sim.get_time(), 4), step=sim.get_step(), grains=int(mobile_ids.size),
                   mobile=float(counts[1:imm_id].sum() * cell), immobile=float(counts[imm_id] * cell),
                   void=float(np.mean(dm < 0)), mean_size=float(counts[mobile_ids].mean() * cell),
                   fields=int(np.max(sim.get_domain_field())) + 1, wall=round(time.time() - t0, 1))
        stats.write(json.dumps(rec) + '\n')
        stats.flush()
        frac = mobile_ids.size / grains0
        for f in fractions:
            # The first state is saved once curvature flow has smoothed the voxel staircase of the start
            if frac <= f and f not in done and sim.get_time() >= 10.0:
                sim.save_hdf5(os.path.join(out, f'state_{len(done):02d}'), user_data={'imm_id': int(imm_id)})
                done.append(f)
                print(json.dumps(rec), flush=True)
        if frac <= min_fraction or mobile_ids.size <= 1:
            sim.save_hdf5(os.path.join(out, 'state_final'), user_data={'imm_id': int(imm_id)})
            print('final', json.dumps(rec), flush=True)
            break
        for _ in range(cycle):
            sim.do_step_update()
        sim.do_recoloring(reinitialize=False)
        sim.do_reinitialization()
        sim.do_interaction_correction()
        sim.do_reinitialization()


def load_state(filename):
    """A simulation restored from an HDF5 state of this example."""
    data = pylset.setup_simulation([4.0, 4.0], [4, 4], device_type='CPU').load_hdf5(filename)
    g = data['grid']
    bcs = {f'bc_{a}': b for a, b in zip('xyz', g['bc'])}
    sim = pylset.setup_simulation([float(v) for v in g['domain_size']], [int(v) for v in g['ndiv']], device_type='CPU',
                                  dtype_gpu=torch.float64, use_coloring=True, **bcs)
    sim.load_hdf5(filename, restore=True)
    return sim


def grain_contours(phi, dm, field_of, mobile, immobile_field, h):
    """Zero contours of each mobile grain in a 2D section, as (grain ID, points, closed). The region of a
    grain is where its field exceeds all other mobile fields, outside the immobile region."""
    imm = phi[immobile_field]
    mobile_fields = sorted({field_of[d] for d in mobile})
    out = []
    for d in np.unique(dm):
        if d not in mobile:
            continue
        f = field_of[d]
        others = [k for k in mobile_fields if k != f]
        g = phi[f] - phi[others].max(axis=0) if others else phi[f]
        g = np.minimum(g, -imm)
        for c in find_contours(g, 0.0):
            idx = np.clip(np.round(c).astype(int), 0, np.array(dm.shape) - 1)
            inside = g[idx[:, 0], idx[:, 1]] > 0
            owners = dm[idx[inside, 0], idx[inside, 1]]
            if owners.size == 0 or np.bincount(owners[owners >= 0]).argmax() != d:
                continue
            closed = np.allclose(c[0], c[-1])
            out.append((d, ((c[:-1] if closed else c) + 0.5) * h, closed))
    return out


def deviations(contours, center, R, tol=0.5, d0=2.0, d1=6.0):
    """Deviation from 90 degrees of the grain boundaries at the circle of radius R."""
    out = []
    for _, q, closed in contours:
        dist = np.abs(np.hypot(q[:, 0] - center[0], q[:, 1] - center[1]) - R)
        on = dist < tol
        n = len(q)
        if on.all() or not on.any():
            continue
        for i in range(n):
            for step in (1, -1):
                j = i + step
                if not closed and not 0 <= j < n:
                    continue
                if not (on[i] and not on[j % n]):
                    continue
                pts, j = [], i
                for _ in range(n):
                    j += step
                    if not closed and not 0 <= j < n:
                        break
                    j %= n
                    if on[j] or dist[j] > d1:
                        break
                    if dist[j] >= d0:
                        pts.append(q[j])
                if len(pts) < 3 or on[j]:
                    continue
                pts = np.array(pts)
                u = np.linalg.svd(pts - pts.mean(0))[2][0]
                radial = (q[i] - center) / np.linalg.norm(q[i] - center)
                out.append(np.degrees(np.arccos(min(1.0, abs(u @ radial)))))
    return np.array(out)


def section_deviations(sim, R, k=None):
    """Deviations in the 2D domain, or in the cross section k of the wire."""
    phi = sim.get_phi()
    dm = sim.get_domain_map()
    if k is not None:
        phi, dm = phi[..., k], dm[..., k]
    ids, fields, mob = sim.get_domain_ids(), sim.get_domain_field(), sim.get_domain_mobile()
    field_of = dict(zip(ids.tolist(), fields.tolist()))
    mobile = {d for d, m in mob.items() if m}
    immobile_field = int(next(field_of[d] for d, m in mob.items() if not m))
    L = sim.get_domain_size()
    h = np.asarray(sim.get_ddiv())[:2]
    return deviations(grain_contours(phi, dm, field_of, mobile, immobile_field, h), (L[0] / 2, L[1] / 2), R)


def summary(name, dev):
    print(name, json.dumps(dict(n=int(dev.size), median=round(float(np.median(dev)), 1),
                                p90=round(float(np.percentile(dev, 90)), 1), max=round(float(dev.max()), 1))), flush=True)


def contacts(state='state_03.h5'):
    for case in ('hole', 'disc'):
        sim = load_state(os.path.join(output_dir(f'example6_{case}'), state))
        summary(f'{case} t = {sim.get_time():.0f}', section_deviations(sim, CASES[case]['R']))
    sim = load_state(os.path.join(output_dir('example6_wire'), state))
    nz = int(sim.get_ndiv()[2])
    dev = np.concatenate([section_deviations(sim, CASES['wire']['R'], k) for k in range(0, nz, 12)])
    summary(f'wire t = {sim.get_time():.0f}, {len(range(0, nz, 12))} cross sections', dev)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode in CASES:
        run(mode)
    elif mode == 'contacts':
        contacts()
    else:
        print(__doc__)
