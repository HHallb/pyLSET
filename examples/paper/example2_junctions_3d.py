"""Example 2 of the paper, 3D part: junction angles with unequal interface energies in 3D.

lens         A lens-shaped grain C between grains A (below) and B (above) on a 256^3 grid, with the
             energy gamma_AB = 0.52 of the flat boundary and 1 against the lens. Young's law gives the
             angle 2 arccos(gamma_AB/2) = 149.9 degrees inside the lens at its rim. The angle is measured
             every 400 time steps in eight planes through the lens axis, from parabolas fitted to the
             boundaries between 3 and 12 grid spacings from the rim and extrapolated to it.
polycrystal  A polycrystal of 300 grains on a 96^3 grid, with the grains assigned at random to two types.
             Boundaries within a type have the energy 0.6 and boundaries between types the energy 1, so
             Young's law gives 145.1 degrees in the minority grain of triple lines with two types. The
             angles are measured in the plane normal to each triple line at t = 40, from parabolas fitted
             to the boundary points within one grid spacing of that plane ('fit'), and from the mean
             directions of the boundary points without a fit ('mean').

    python example2_junctions_3d.py lens [--N 256] [--gamma 0.52] [--no-weights]
    python example2_junctions_3d.py polycrystal [--gamma 0.6] [--no-weights]

With --gamma 1 the energies are equal and all angles should be 120 degrees. Results are printed and
written to output/example2_3d/. The lens on 256^3 takes about 2.5 hours on a GPU, the polycrystal about
half an hour.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy import ndimage, optimize
from scipy.spatial import cKDTree
from skimage import measure

from common import pylset, device_options, output_dir

SLAB = 1.0


def interp(f, p):
    return ndimage.map_coordinates(f, p.T, order=3, mode='nearest')


def boundary(fi, fj, fk):
    pts = []
    for c in measure.find_contours(fi - fj, 0.0):
        keep = interp(fi, c) > interp(fk, c)
        pts.append(c[keep])
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def junction_angles(fields, guess, d0=3.0, d1=12.0):
    """fields: three 2D arrays (grid index coordinates). Returns the angles in each domain (degrees),
    the junction point and the three tangents. The angle of domain i lies between its two boundaries."""
    f = fields
    spread = lambda p: (interp(f[0], p[None])[0] - interp(f[1], p[None])[0]) ** 2 + \
        (interp(f[1], p[None])[0] - interp(f[2], p[None])[0]) ** 2 + (interp(f[2], p[None])[0] - interp(f[0], p[None])[0]) ** 2
    j = optimize.minimize(spread, np.asarray(guess, float), method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-10)).x
    tang = {}
    for (a, b, c) in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        p = boundary(f[a], f[b], f[c])
        d = np.linalg.norm(p - j, axis=1)
        q = p[(d >= d0) & (d <= d1)] - j
        if len(q) < 4:
            return None
        e1 = q.mean(axis=0)
        e1 /= np.linalg.norm(e1)
        e2 = np.array([-e1[1], e1[0]])
        xx, yy = q @ e1, q @ e2
        A = np.column_stack([np.ones_like(xx), xx, xx ** 2])
        coef = np.linalg.lstsq(A, yy, rcond=None)[0]
        t = e1 + coef[1] * e2                           # slope at the foot of the junction
        tang[(a, b)] = t / np.linalg.norm(t)
    ang = {k: np.degrees(np.arctan2(t[1], t[0])) % 360.0 for k, t in tang.items()}
    res = []
    for g in range(3):
        bnd = [k for k in ang if g in k]
        a1, a2 = ang[bnd[0]], ang[bnd[1]]
        other = [ang[k] for k in ang if g not in k][0]
        gap = (a2 - a1) % 360.0
        if (other - a1) % 360.0 < gap:
            gap = 360.0 - gap
        res.append(gap)
    return res, j, tang


def measure_angles(sim, types, D0=2.0, D1=6.0, fit=False):
    """fit=False takes the mean direction of the boundary points in the window, fit=True the tangent at the
    line of a parabola y = c0 + c1 x + c2 x^2 fitted to them in the frame of the mean direction."""
    N = sim.get_domain_map().shape[0]
    dm = sim.get_domain_map()
    pm = sim.get_phi_max()
    if np.any(dm < 0):                                  # thin gaps at junctions take the nearest domain
        from scipy import ndimage
        near = ndimage.distance_transform_edt(dm < 0, return_distances=False, return_indices=True)
        dm = dm[tuple(near)]
    # Triple line cells: 2x2x2 cells with three distinct domains (periodic)
    corners = np.stack([np.roll(dm, (-i, -j, -k), axis=(0, 1, 2)) for i in (0, 1) for j in (0, 1) for k in (0, 1)], axis=-1)
    cs = np.sort(corners, axis=-1)
    distinct = 1 + np.sum(np.diff(cs, axis=-1) != 0, axis=-1)
    quad = np.argwhere(distinct >= 4) + 1.0
    idx = np.argwhere(distinct == 3)
    tl_pos = idx + 1.0                                  # cell center in voxel center units (+0.5 convention)
    tl_lab = np.array([np.unique(cs[tuple(i)]) for i in idx])
    # Boundary points: zero crossings along edges between different domains
    pts, labs = [], []
    for ax in range(3):
        nb = np.roll(dm, -1, axis=ax)
        pn = np.roll(pm, -1, axis=ax)
        e = np.argwhere(dm != nb)
        a, b = dm[tuple(e.T)], nb[tuple(e.T)]
        pa, pb = pm[tuple(e.T)], pn[tuple(e.T)]
        s = np.clip(pa / np.maximum(pa + pb, 1e-12), 0.0, 1.0)
        p = e + 0.5
        p[:, ax] += s
        pts.append(p); labs.append(np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1))
    pts = np.concatenate(pts) % N
    labs = np.concatenate(labs)
    tree = cKDTree(pts, boxsize=N)
    tl_tree = cKDTree(tl_pos % N, boxsize=N)
    q_tree = cKDTree(quad % N, boxsize=N) if len(quad) else None
    out = []
    for p, lab in zip(tl_pos, tl_lab):
        if q_tree is not None and q_tree.query_ball_point(p % N, 4.0):
            continue
        # Line tangent from nearby cells of the same triple
        near = [j for j in tl_tree.query_ball_point(p % N, 4.0) if np.array_equal(tl_lab[j], lab)]
        if len(near) < 4:
            continue
        d = tl_pos[near] - p
        d -= N * np.round(d / N)
        t = np.linalg.svd(d - d.mean(axis=0))[2][0]
        cand = tree.query_ball_point(p % N, D1)
        if not cand:
            continue
        cand = np.array(cand)
        v = pts[cand] - p
        v -= N * np.round(v / N)
        if fit:                                         # thin slab normal to the line, as a slice
            keep = np.abs(v @ t) <= SLAB
            cand, v = cand[keep], v[keep]
        v -= np.outer(v @ t, t)                         # projection on the plane normal to the line
        r = np.linalg.norm(v, axis=1)
        dirs = {}
        ok = True
        for pair in ((lab[0], lab[1]), (lab[0], lab[2]), (lab[1], lab[2])):
            m = (labs[cand, 0] == pair[0]) & (labs[cand, 1] == pair[1]) & (r >= D0)
            if m.sum() < 4:
                ok = False
                break
            u = v[m].mean(axis=0)
            u /= np.linalg.norm(u)
            if fit:
                w = np.cross(t, u)
                xs, ys = v[m] @ u, v[m] @ w
                if m.sum() < 6 or np.ptp(xs) < 2.0:
                    ok = False
                    break
                c1 = np.polyfit(xs, ys, 2)[1]
                u = (u + c1 * w) / np.hypot(1.0, c1)
            dirs[pair] = u
        if not ok:
            continue
        e1 = dirs[(lab[0], lab[1])]
        e2 = np.cross(t, e1)
        ang = {k: np.degrees(np.arctan2(u @ e2, u @ e1)) % 360.0 for k, u in dirs.items()}
        rec = {}
        for g in lab:
            bnd = [k for k in ang if g in k]           # the two boundaries of grain g
            a1, a2 = ang[bnd[0]], ang[bnd[1]]
            other = [ang[k] for k in ang if g not in k][0]
            gap = (a2 - a1) % 360.0
            # the sector of grain g is the one between its two boundaries not containing the third
            if (other - a1) % 360.0 < gap:
                gap = 360.0 - gap
            rec[int(g)] = gap
        out.append(dict(labels=[int(x) for x in lab], types=[int(types[x]) for x in lab], chi=rec))
    return out


def summarize(meas, g_low):
    chi_b = 2.0 * np.degrees(np.arccos(g_low / 2.0))
    groups = {'AAA/BBB': [], 'odd grain of AAB/ABB': [], 'pair grains of AAB/ABB': []}
    for m in meas:
        ty = m['types']
        if len(set(ty)) == 1:
            groups['AAA/BBB'] += list(m['chi'].values())
        else:
            odd = [g for g, tt in zip(m['labels'], ty) if ty.count(tt) == 1][0]
            groups['odd grain of AAB/ABB'].append(m['chi'][odd])
            groups['pair grains of AAB/ABB'] += [m['chi'][g] for g in m['labels'] if g != odd]
    exact = {'AAA/BBB': 120.0, 'odd grain of AAB/ABB': chi_b, 'pair grains of AAB/ABB': (360.0 - chi_b) / 2.0}
    res = {}
    for k, v in groups.items():
        v = np.array(v)
        if v.size:
            q = np.percentile(v, [25, 50, 75])
            res[k] = dict(n=int(v.size), exact=exact[k], median=q[1], q25=q[0], q75=q[2], mean=float(v.mean()))
    return res


def run_lens(N=256, gamma_ab=0.52, weighting=True, t_end=None):
    sim = pylset.setup_simulation([float(N)] * 3, [N] * 3, dtype_gpu=torch.float64, correction_method='Source',
                                  junction_weighting=weighting, **device_options())
    x, y, z = sim.get_meshgrid()
    z0, cx, cy = N / 2 + 0.3, N / 2 + 0.2, N / 2 - 0.1         # off the grid points
    a = 0.3 * N                                                   # rim radius
    th = np.radians(60.0)
    rho, d = a / np.sin(th), a / np.tan(th)
    r2 = (x - cx) ** 2 + (y - cy) ** 2
    lens = (r2 + (z - (z0 - d)) ** 2 < rho ** 2) & (r2 + (z - (z0 + d)) ** 2 < rho ** 2)
    sim.set_phi(sim.do_sdf(np.where(lens, 3, np.where(z < z0, 1, 2))))
    G = {(1, 2): gamma_ab, (1, 3): 1.0, (2, 3): 1.0}
    sim.set_interface_energy(lambda a_, b_, n: np.array([G[(min(i, j), max(i, j))] for i, j in zip(a_, b_)]))
    exact = 2 * np.degrees(np.arccos(gamma_ab / 2))
    v0 = None
    t0 = time.time()
    hist = []
    while t_end is None or sim.get_time() < t_end:
        sim.do_step_update()
        if sim.get_step() % 20 == 0:
            sim.do_reinitialization()
            sim.do_property_update()
        if sim.get_step() % 400 == 0:
            phi = sim.get_phi()
            vol = float((phi[2] > 0).sum())
            v0 = v0 or float(lens.sum())
            if vol < 0.1 * v0:
                break
            chis = []
            for ang in np.arange(0.0, 180.0, 22.5):           # planes through the axis
                c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
                u = np.arange(N) + 0.5 - N / 2
                zz = np.arange(N) + 0.5
                U, Z = np.meshgrid(u, zz, indexing='ij')
                pts = np.stack([cx + U * c - 0.5, cy + U * s - 0.5, Z - 0.5])   # grid index coordinates
                sl = [ndimage.map_coordinates(phi[k], pts, order=3, mode='grid-wrap') for k in range(3)]
                inside = np.argwhere(sl[2] > 0)
                if inside.size == 0:
                    continue
                for gx in (inside[:, 0].min(), inside[:, 0].max()):
                    r = junction_angles(sl, [gx, z0 - 0.5])
                    if r:
                        chis.append(r[0][2])
            rec = dict(t=round(sim.get_time(), 2), chi=round(float(np.mean(chis)), 2), chi_sd=round(float(np.std(chis)), 2),
                       n=len(chis), volume_fraction=round(vol / v0, 3), exact=round(exact, 2), wall=round(time.time() - t0, 1))
            hist.append(rec)
            print(json.dumps(rec), flush=True)
    tag = f'lens_N{N}_g{gamma_ab}_w{int(weighting)}'
    json.dump(dict(N=N, weighting=weighting, gamma_ab=gamma_ab, exact=exact, hist=hist),
              open(os.path.join(output_dir('example2_3d'), tag + '.json'), 'w'))


def run_polycrystal(gamma_low=0.6, weighting=True, N=96, grains=300, t_end=40.0):
    sim = pylset.setup_simulation([float(N)] * 3, [N] * 3, dtype_gpu=torch.float64, correction_method='Source',
                                  use_coloring=True, junction_weighting=weighting, **device_options())
    labels = sim.do_voronoi_labels(grains, seed=11)
    sim.set_phi(sim.do_sdf(labels))
    types = np.random.default_rng(7).integers(0, 2, size=int(labels.max()) + 1)
    sim.set_interface_energy(lambda a, b, n: np.where(types[a] == types[b], gamma_low, 1.0))
    t0 = time.time()
    while sim.get_time() < t_end:
        sim.do_step_update()
        sim.do_interaction_correction()
        if sim.get_step() % 20 == 0:
            sim.do_reinitialization()
            sim.do_recoloring()
            sim.do_property_update()
    res = dict(t=round(sim.get_time(), 2), grains=len(sim.get_domain_volumes()), wall=round(time.time() - t0, 1),
               fit=summarize(measure_angles(sim, types, 2.0, 9.0, fit=True), gamma_low),
               mean=summarize(measure_angles(sim, types, 3.0, 9.0), gamma_low))
    print(json.dumps(res, indent=1), flush=True)
    tag = f'polycrystal_g{gamma_low}_w{int(weighting)}'
    json.dump(res, open(os.path.join(output_dir('example2_3d'), tag + '.json'), 'w'), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('case', choices=('lens', 'polycrystal'))
    p.add_argument('--gamma', type=float, default=None, help='lower energy (0.52 for the lens, 0.6 for the polycrystal)')
    p.add_argument('--no-weights', action='store_true', help='source term correction without junction weights')
    p.add_argument('--N', type=int, default=None, help='grid points per axis (256 for the lens, 96 for the polycrystal)')
    p.add_argument('--t-end', type=float, default=None, help='end time (lens: until 10%% of its volume remains)')
    a = p.parse_args()
    if a.case == 'lens':
        run_lens(N=a.N or 256, gamma_ab=a.gamma or 0.52, weighting=not a.no_weights, t_end=a.t_end)
    else:
        run_polycrystal(gamma_low=a.gamma or 0.6, weighting=not a.no_weights, N=a.N or 96, t_end=a.t_end or 40.0)


if __name__ == '__main__':
    main()
