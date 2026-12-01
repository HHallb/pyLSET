"""Example 5 of the paper: grain growth in a 3D polycrystal, and the scaling with grid size.

run      Isotropic grain growth in a periodic Voronoi polycrystal on a 512^3 grid, with a mean equivalent
         diameter of 20 grid spacings (32 042 grains), coloring, single precision and the MBO projection.
         Every 20 time steps the regions are recolored, and the fields are reinitialized, corrected and
         reinitialized again. The run stops when 10 percent of the grains remain, after about 15.5 hours
         and with a peak of 33 GiB on a GPU with 48 GB. It writes a checkpoint every 25 cycles and continues
         from it when started again with the same arguments.
stats    The parabolic growth constant K of <R>^2 for t >= 300, the ratio rho = <R>^2/<R^2>, the size
         distribution averaged from t = 400 and the mean number of faces of the final state, to compare with
         the steady state of Miyoshi et al. (2017).
scaling  Time per step and peak GPU memory for grids from 64^3 to 576^3 at a fixed mean grain size, in
         single and double precision, on the GPU and on four CPU threads (Table 2).

    python example5_grain_growth_3d.py run [--N 512]
    python example5_grain_growth_3d.py stats [--N 512]
    python example5_grain_growth_3d.py scaling --N 256 --device GPU --dtype float32

The grain volumes are taken from the domain map after the recoloring, before the interaction correction,
and are scaled to fill the domain. The final state is also evaluated after the correction.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from common import pylset, device_options, output_dir


def face_counts(dm, ids, dev):
    """Number of distinct face neighbors (6 connectivity, periodic) of each grain in `ids`."""
    d = torch.as_tensor(dm, device=dev).to(torch.int64)
    span = int(d.max()) + 2
    keys = []
    for a in range(d.ndim):
        nb = torch.roll(d, -1, dims=a)
        m = (d != nb) & (d >= 0) & (nb >= 0)
        x, y = d[m], nb[m]
        keys.append(torch.unique(torch.minimum(x, y) * span + torch.maximum(x, y)))
        del nb, m, x, y
    keys = torch.unique(torch.cat(keys))
    counts = torch.bincount(torch.cat([keys // span, keys % span]), minlength=span).cpu().numpy()
    return counts[ids]


def n_fields(sim):
    return int(np.max(sim.get_domain_field())) + 1


def setup(N, dtype, device, compile=True):
    opts = device_options(device)
    sim = pylset.setup_simulation([float(N)] * 3, [N] * 3, dtype_gpu=getattr(torch, dtype),
                                  dtype_cpu=np.float64 if dtype == 'float64' else np.float32, use_coloring=True,
                                  use_compile=compile, correction_method='MBO', **opts)
    cuda = opts['device_type'] == 'GPU'
    dev = torch.device(f"cuda:{opts['device_number']}") if cuda else torch.device('cpu')
    sync = (lambda: torch.cuda.synchronize(dev)) if cuda else (lambda: None)
    return sim, cuda, dev, sync


def run(N=512, diameter=20.0, dtype='float32', device=None, cycle=20, min_fraction=0.1,
        snapshots=(1.0, 0.5, 0.2, 0.1), dist_every=10, checkpoint_every=25, seed=1):
    out = output_dir(f'example5_N{N}')
    sim, cuda, dev, sync = setup(N, dtype, device)
    ckpt = os.path.join(out, 'checkpoint.h5')
    tmp = os.path.join(out, 'checkpoint_tmp.h5')
    meta_file = os.path.join(out, 'meta.json')
    if os.path.exists(ckpt) and os.path.exists(meta_file):
        meta = json.load(open(meta_file))
        sim.load_hdf5(ckpt, restore=True)
        print(f'Continued at t = {sim.get_time():.2f}, step {sim.get_step()}', flush=True)
    else:
        grains = int(round(N ** 3 / (np.pi / 6.0 * diameter ** 3)))
        t0 = time.time()
        labels = sim.do_voronoi_labels(grains, seed=seed)
        sim.set_phi(sim.do_sdf(labels))
        del labels
        meta = dict(N=N, diameter=diameter, dtype=dtype, grains0=grains, fields0=n_fields(sim), dtime=sim.get_dtime(),
                    setup_s=round(time.time() - t0, 1), snapshots_done=[], cycle=cycle)
        json.dump(meta, open(meta_file, 'w'), indent=1)
        print(f"Setup of {grains} grains in {meta['fields0']} fields: {meta['setup_s']} s", flush=True)
    grains0 = meta['grains0']
    n_cycle = sim.get_step() // cycle
    while True:
        tw = {}
        a = time.perf_counter()
        for _ in range(cycle):
            sim.do_step_update()
        sync()
        tw['steps'] = time.perf_counter() - a
        a = time.perf_counter()
        moved = sim.do_recoloring(reinitialize=False)
        sync()
        tw['recolor'] = time.perf_counter() - a
        dm = sim.get_domain_map()                  # before the correction, see the docstring
        a = time.perf_counter()
        sim.do_reinitialization()
        sim.do_interaction_correction()
        sim.do_reinitialization()
        sync()
        tw['reinit_correct'] = time.perf_counter() - a
        counts = np.bincount(dm.ravel() + 1)[1:]
        ids = np.flatnonzero(counts)
        vols = counts[ids]
        n_cycle += 1
        rec = dict(cycle=n_cycle, step=sim.get_step(), time=round(sim.get_time(), 4), grains=int(ids.size),
                   mean_volume=float(vols.mean()), fields=n_fields(sim), moved=int(moved),
                   void=float(np.mean(dm < 0)), wall={k: round(v, 2) for k, v in tw.items()},
                   gpu_peak_GiB=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if cuda else None)
        with open(os.path.join(out, 'stats.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
        if n_cycle % dist_every == 0:
            np.savez_compressed(os.path.join(out, f'dist_{n_cycle:06d}.npz'), ids=ids, volumes=vols,
                                faces=face_counts(dm, ids, dev), time=sim.get_time())
        frac = ids.size / grains0
        for s in snapshots:
            if frac <= s and s not in meta['snapshots_done']:
                np.savez_compressed(os.path.join(out, f'snap_{n_cycle:06d}.npz'), domain_map=dm.astype(np.int32),
                                    time=sim.get_time(), fraction=s)
                meta['snapshots_done'].append(s)
                json.dump(meta, open(meta_file, 'w'), indent=1)
                print(f'Snapshot at t = {sim.get_time():.2f}, {ids.size} grains ({frac:.3f} of the initial)', flush=True)
        if n_cycle % checkpoint_every == 0:
            sim.save_hdf5(tmp)
            os.replace(tmp, ckpt)
        if n_cycle % 10 == 0:
            print(json.dumps(rec), flush=True)
        if frac <= min_fraction:
            break
    sim.save_hdf5(tmp)
    os.replace(tmp, ckpt)
    dm = sim.get_domain_map()                      # after the correction
    counts = np.bincount(dm.ravel() + 1)[1:]
    ids = np.flatnonzero(counts)
    np.savez_compressed(os.path.join(out, 'final_corrected.npz'), ids=ids, volumes=counts[ids],
                        faces=face_counts(dm, ids, dev), time=sim.get_time(), void=float(np.mean(dm < 0)))
    print(f'Finished at t = {sim.get_time():.2f} with {ids.size} grains', flush=True)


def stats(N=512):
    out = output_dir(f'example5_N{N}')
    L3 = float(N) ** 3

    def radii(v):
        v = v.astype(float) * L3 / v.sum()         # the maps before the correction leave thin gaps
        return (3 * v / (4 * np.pi)) ** (1 / 3)

    files = sorted(glob.glob(os.path.join(out, 'dist_*.npz')))
    t, Rm, rho = [], [], []
    for f in files:
        d = np.load(f)
        R = radii(d['volumes'])
        t.append(float(d['time']))
        Rm.append(R.mean())
        rho.append(R.mean() ** 2 / (R ** 2).mean())
    t, Rm, rho = map(np.array, (t, Rm, rho))
    late = t >= 300.0
    K = np.polyfit(t[late], Rm[late] ** 2, 1)[0]
    res = dict(K=round(float(K), 4), K_miyoshi=0.479, t_fit=[300.0, float(t.max())],
               rho_late=round(float(rho[late].mean()), 4), rho_miyoshi=0.866)
    bins = np.arange(0, 2.6001, 0.1)
    hs = [np.histogram(radii(np.load(f)['volumes']) / radii(np.load(f)['volumes']).mean(), bins=bins, density=True)[0]
          for f, tf in zip(files, t) if tf >= 400.0]
    res['distribution'] = dict(bins=bins.round(2).tolist(), mean=np.mean(hs, 0).round(4).tolist(),
                               std=np.std(hs, 0).round(4).tolist(), states=len(hs))
    fin = os.path.join(out, 'final_corrected.npz')
    if os.path.exists(fin):
        d = np.load(fin)
        Rf = (3 * d['volumes'].astype(float) / (4 * np.pi)) ** (1 / 3)
        res['final'] = dict(t=round(float(d['time']), 1), grains=int(d['ids'].size),
                            mean_faces=round(float(d['faces'].mean()), 2),
                            rho=round(float(Rf.mean() ** 2 / (Rf ** 2).mean()), 4))
    json.dump(res, open(os.path.join(out, 'statistics.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'distribution'}, indent=1))


def scaling(N=128, device=None, dtype='float32', diameter=20.0, cycle=20, cycles=2):
    """One warm up cycle, which compiles the functions, and `cycles` timed cycles."""
    rec = dict(N=N, device=device_options(device)['device_type'], dtype=dtype)
    grains = int(round(N ** 3 / (np.pi / 6.0 * diameter ** 3)))
    rec['grains'] = grains
    try:
        sim, cuda, dev, sync = setup(N, dtype, device)
        sim.set_phi(sim.do_sdf(sim.do_voronoi_labels(grains, seed=1)))
        rec['fields'] = n_fields(sim)
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)

        def one_cycle():
            for _ in range(cycle):
                sim.do_step_update()
            sim.do_recoloring(reinitialize=False)
            sim.do_reinitialization()
            sim.do_interaction_correction()
            sim.do_reinitialization()
            sync()

        one_cycle()
        a = time.perf_counter()
        for _ in range(cycles):
            one_cycle()
        rec['s_per_step'] = round((time.perf_counter() - a) / (cycle * cycles), 4)
        if cuda:
            rec['gpu_peak_GiB'] = round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2)
        rec['ok'] = True
    except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError) as err:
        rec['ok'] = False
        rec['error'] = f'{type(err).__name__}: {str(err)[:200]}'
    print(json.dumps(rec), flush=True)
    with open(os.path.join(output_dir('example5_scaling'), 'scaling.jsonl'), 'a') as f:
        f.write(json.dumps(rec) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('run', 'stats', 'scaling'))
    p.add_argument('--N', type=int, default=None, help='grid points per axis (512 for run and stats)')
    p.add_argument('--device', default=None, help="'GPU' or 'CPU' (default GPU if available)")
    p.add_argument('--dtype', default='float32', choices=('float32', 'float64'))
    a = p.parse_args()
    if a.mode == 'run':
        run(N=a.N or 512, dtype=a.dtype, device=a.device)
    elif a.mode == 'stats':
        stats(N=a.N or 512)
    else:
        scaling(N=a.N or 128, device=a.device, dtype=a.dtype)


if __name__ == '__main__':
    main()
