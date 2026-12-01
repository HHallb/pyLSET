# Copyright (C) 2026 Håkan Hallberg
# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE file for full license text

"""
Tests for pyLSET. Run from the repository root with

    python -m unittest discover -s tests -v

or with pytest. The tests run on the CPU by default. Set the environment
variable PYLSET_TEST_DEVICE to 'gpu:<number>' to run them on a GPU, and
PYLSET_TEST_DTYPE to 'float32' to use single precision.
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
import numpy as np
import torch
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import pylset

try:
    import gmsh  # noqa: F401
    HAVE_GMSH = True
except ImportError:
    HAVE_GMSH = False

try:
    import skfmm  # noqa: F401
    HAVE_SKFMM = True
except ImportError:
    HAVE_SKFMM = False


TEST_DEVICE = os.environ.get('PYLSET_TEST_DEVICE', 'cpu').lower()
TEST_DTYPE = torch.float32 if os.environ.get('PYLSET_TEST_DTYPE', 'float64') == 'float32' else torch.float64
EXACT_TOL = 1.0e-5 if TEST_DTYPE == torch.float32 else 1.0e-9


def make_sim(domain_size, ndiv, **kwargs):
    cfg = dict(device_type='CPU', torch_threads=4, torch_threads_interop=4, dtype_gpu=TEST_DTYPE)
    if TEST_DEVICE.startswith('gpu'):
        cfg['device_type'] = 'GPU'
        cfg['device_number'] = int(TEST_DEVICE.split(':')[1]) if ':' in TEST_DEVICE else 0
    cfg.update(kwargs)
    return pylset.setup_simulation(domain_size, ndiv, config=cfg)


class test_grid_and_operators(unittest.TestCase):

    def test_dimension_from_ndiv(self):
        self.assertEqual(make_sim([1.0, 2.0], [10, 20]).get_ndim(), 2)
        self.assertEqual(make_sim([1.0, 1.0, 1.0], [8, 8, 8]).get_ndim(), 3)
        with self.assertRaises(ValueError):
            make_sim([1.0, 1.0], [10, 10, 10])
        with self.assertRaises(ValueError):
            make_sim([1.0, 1.0], [10, 10], bc_x='Neumann')

    def test_shift_periodic_and_mirror(self):
        sim = make_sim([5.0, 5.0], [5, 5], bc_x='Periodic', bc_y='Mirror')
        f = torch.arange(25, dtype=torch.float64).reshape(5, 5)
        gx = sim.get_shifted(f, 0, 1)
        self.assertTrue(torch.equal(gx[4], f[0]))          # periodic wrap
        gy = sim.get_shifted(f, 1, 1)
        self.assertTrue(torch.equal(gy[:, 4], f[:, 4]))    # mirror, ghost value equals boundary cell
        gy = sim.get_shifted(f, 1, -2)
        self.assertTrue(torch.equal(gy[:, 0], f[:, 1]))    # mirror, second ghost layer

    def test_laplacian_convergence(self):
        errors = []
        for n in (32, 64):
            sim = make_sim([1.0, 1.0], [n, n])
            x, y = sim.get_meshgrid()
            k = 2.0 * np.pi
            f = sim.to_device(np.sin(k * x) * np.cos(k * y))
            exact = -2.0 * k ** 2 * np.sin(k * x) * np.cos(k * y)
            errors.append(np.max(np.abs(sim.to_host(sim.get_laplacian(f)) - exact)))
        self.assertGreater(errors[0] / errors[1], 3.5)    # second order

    def test_smooth_area_and_volume(self):
        sim = make_sim([64.0, 64.0], [64, 64], band_width=None)
        x, y = sim.get_meshgrid()
        phi = 15.3 - np.sqrt((x - 31.6) ** 2 + (y - 32.2) ** 2)
        # The smoothing overestimates a circle by about 0.13 (width/R)^2 (0.13 percent here)
        rel = sim.get_smooth_area(phi) / (np.pi * 15.3 ** 2) - 1.0
        self.assertLess(abs(rel - 0.13 * (1.5 / 15.3) ** 2), 5.0e-4)
        both = sim.get_smooth_area(sim.to_device(np.stack([phi, -phi])))
        self.assertAlmostEqual(float(both[0] + both[1]), 64.0 * 64.0, places=3)
        with self.assertRaises(ValueError):
            sim.get_smooth_volume(phi)
        sim3 = make_sim([32.0, 32.0, 32.0], [32, 32, 32], band_width=None)
        x, y, z = sim3.get_meshgrid()
        phi3 = 9.4 - np.sqrt((x - 16.2) ** 2 + (y - 15.7) ** 2 + (z - 16.1) ** 2)
        # The smoothing overestimates a sphere by about 0.39 (width/R)^2 (1.0 percent here)
        rel = sim3.get_smooth_volume(phi3) / (4.0 / 3.0 * np.pi * 9.4 ** 3) - 1.0
        self.assertLess(abs(rel - 0.39 * (1.5 / 9.4) ** 2), 2.0e-3)

    def test_curvature_of_circle(self):
        sim = make_sim([64.0, 64.0], [64, 64])
        x, y = sim.get_meshgrid()
        r = np.sqrt((x - 32.0) ** 2 + (y - 32.0) ** 2)
        R = 15.0
        kappa = sim.to_host(sim.get_mean_curvature(sim.to_device(R - r)))
        band = np.abs(r - R) < 1.0
        self.assertLess(np.max(np.abs(kappa[band] - 1.0 / r[band])), 2.0e-3)


class test_signed_distance(unittest.TestCase):

    def test_half_voxel_convention_planar(self):
        for method in ['EDT', 'FSM', 'Brute'] + (['FMM'] if HAVE_SKFMM else []):
            sim = make_sim([32.0, 8.0], [32, 8], bc_x='Mirror', bc_y='Periodic', band_width=None)
            labels = np.where(np.arange(32)[:, None] < 16, 1, 2) * np.ones((1, 8), dtype=int)
            phi = sim.do_sdf(labels, method=method)
            expected = 16.0 - sim.get_meshgrid()[0]
            self.assertLess(np.max(np.abs(phi[0] - expected)), 1.0e-6, msg=method)
            self.assertLess(np.max(np.abs(phi[1] + expected)), 1.0e-6, msg=method)

    def test_disk_accuracy(self):
        R, c = 12.3, (31.4, 30.7)
        for method in ['EDT', 'FSM', 'Brute'] + (['FMM'] if HAVE_SKFMM else []):
            sim = make_sim([64.0, 64.0], [64, 64], band_width=8.0)
            labels = sim.do_sphere_labels(R, center=c)
            phi = sim.do_sdf(labels, method=method)
            x, y = sim.get_meshgrid()
            exact = R - np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2)
            band = np.abs(exact) < 4.0
            err = np.abs(phi[0][band] - exact[band])
            self.assertLess(np.max(err), 0.75, msg=method)
            self.assertLess(np.sqrt(np.mean(err ** 2)), 0.35, msg=method)

    def test_periodic_wrap(self):
        R, c = 10.0, (2.0, 60.0)
        for method in ['EDT', 'FSM']:
            sim = make_sim([64.0, 64.0], [64, 64], band_width=None)
            x, y = sim.get_meshgrid()
            dx = np.minimum(np.abs(x - c[0]), 64.0 - np.abs(x - c[0]))
            dy = np.minimum(np.abs(y - c[1]), 64.0 - np.abs(y - c[1]))
            exact = R - np.sqrt(dx ** 2 + dy ** 2)
            labels = np.where(exact >= 0, 1, 2)
            phi = sim.do_sdf(labels, method=method)
            band = np.abs(exact) < 6.0
            self.assertLess(np.max(np.abs(phi[0][band] - exact[band])), 0.75, msg=method)

    def test_mirror_needs_no_padding(self):
        # A computation with mirror boundaries must equal one on an explicitly
        # mirror padded grid, cropped back to the original domain
        R, c, p = 10.0, (3.0, 32.0), 16
        sim = make_sim([64.0, 64.0], [64, 64], bc_x='Mirror', bc_y='Mirror', band_width=None)
        x, y = sim.get_meshgrid()
        labels = np.where((x - c[0]) ** 2 + (y - c[1]) ** 2 <= R ** 2, 1, 2)
        sim_big = make_sim([64.0 + 2 * p, 64.0], [64 + 2 * p, 64], bc_x='Mirror', bc_y='Mirror', band_width=None)
        labels_big = np.pad(labels, ((p, p), (0, 0)), mode='symmetric')
        for method in ['EDT', 'FSM']:
            phi = sim.do_sdf(labels, method=method)
            phi_big = sim_big.do_sdf(labels_big, method=method)[:, p:-p, :]
            band = np.abs(phi[0]) < 8.0
            self.assertLess(np.max(np.abs(phi[0][band] - phi_big[0][band])), EXACT_TOL, msg=method)

    def test_fsm_3d(self):
        sim = make_sim([24.0, 24.0, 24.0], [24, 24, 24], band_width=5.0)
        R, c = 7.3, (12.2, 11.6, 12.5)
        labels = sim.do_sphere_labels(R, center=c)
        phi_fsm = sim.do_sdf(labels, method='FSM')
        phi_edt = sim.do_sdf(labels, method='EDT')
        x, y, z = sim.get_meshgrid()
        exact = R - np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)
        band = np.abs(exact) < 4.0
        self.assertLess(np.max(np.abs(phi_fsm[0][band] - exact[band])), 0.9)
        self.assertLess(np.max(np.abs(phi_edt[0][band] - exact[band])), 0.9)


class test_reinitialization(unittest.TestCase):

    def _distorted_circle(self, sim, R, c):
        x, y = sim.get_meshgrid()
        exact = R - np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2)
        distortion = 0.4 + 1.2 * x / sim.get_domain_size()[0]
        return exact, exact * distortion

    def test_pde_reinit_drift_is_second_order(self):
        # The zero contour must move less than 3e-4 grid spacings per call for a circle of radius 16
        from skimage import measure
        def contour_area(f):
            c = max(measure.find_contours(f, 0.0), key=len)
            return 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], 1)) - np.dot(c[:, 1], np.roll(c[:, 0], 1)))
        sim = make_sim([64.0, 64.0], [64, 64], band_width=6.0)
        x, y = sim.get_meshgrid()
        exact = np.clip(16.0 - np.sqrt((x - 32.1) ** 2 + (y - 31.7) ** 2), -6.0, 6.0)
        sim.set_phi(np.stack([exact, -exact]))
        for _ in range(10):
            sim.do_reinitialization(method='PDE')
        drift = (contour_area(sim.get_phi()[0]) - contour_area(exact)) / (2.0 * np.pi * 16.0) / 10.0
        self.assertLess(abs(drift), 3.0e-4)

    def test_pde_reinit_keeps_flat_interface(self):
        # A flat interface off the grid points must not move, also in single precision,
        # where the second difference of a linear field is rounding noise
        sim = make_sim([32.0, 8.0], [32, 8], bc_x='Mirror')
        x, _ = sim.get_meshgrid()
        for x0 in (16.123, 16.37, 15.81):
            sim.set_phi(np.stack([x0 - x, x - x0]))
            sim.do_reinitialization(method='PDE')
            row = sim.get_phi()[0][:, 4]
            i = np.flatnonzero((row[:-1] > 0) & (row[1:] <= 0))[0]
            xz = x[i, 4] + row[i] / (row[i] - row[i + 1])
            self.assertAlmostEqual(xz, x0, delta=1.0e-3)

    def test_pde_reinit_compiled_matches_eager(self):
        # The compiled iteration must give the same field as the uncompiled one
        sim = make_sim([48.0, 40.0], [48, 40], band_width=6.0, bc_x='Mirror')
        _, distorted = self._distorted_circle(sim, 11.3, (23.6, 20.2))
        phi0 = sim.to_device(distorted)
        band = sim._get_band_distance()
        eager = sim.to_host(sim._reinit_pde(phi0, band))
        sim._use_compile = True
        try:
            compiled = sim.to_host(sim._reinit_pde(phi0, band))
        except Exception as err:
            self.skipTest(f'torch.compile not available: {err}')
        tol = 1.0e-10 if TEST_DTYPE == torch.float64 else 1.0e-4
        self.assertLess(np.max(np.abs(compiled - eager)), tol)

    def test_block_reinit_matches_dense(self):
        # Reinitialization restricted to active blocks gives the dense result inside the band
        for ndiv, bc in (([64, 64, 64], 'Periodic'), ([128, 96], 'Mirror')):
            sims = []
            for block in (None, 8):
                sim = make_sim([float(n) for n in ndiv], ndiv, use_coloring=True, block_size=block, bc_x=bc)
                sim._block_max_fraction = 1.0                          # use blocks whatever the fraction
                sim.set_phi(sim.do_sdf(sim.do_voronoi_labels(30, seed=2)))
                for _ in range(10):
                    sim.do_step_update()
                sims.append(sim)
            self.assertTrue(torch.equal(sims[0]._phi_d, sims[1]._phi_d))
            self.assertIsNotNone(sims[1]._get_block_shape())
            calls = []
            orig = sims[1]._reinit_pde_blocks
            sims[1]._reinit_pde_blocks = lambda *a, **k: calls.append(orig(*a, **k)) or calls[-1]
            for sim in sims:
                sim.do_reinitialization()
            self.assertTrue(calls and all(calls))                     # the block path was taken
            a, b = sims[0].get_phi(), sims[1].get_phi()
            inside = np.abs(a) < sims[0]._get_band_distance(None) - 2.0
            self.assertLess(np.abs(a - b)[inside].max(), 1e-5 if TEST_DTYPE == torch.float32 else 1e-6)
            self.assertLess(np.abs(a - b).max(), 0.01)

    def test_reinit_methods(self):
        R, c = 14.2, (32.3, 31.8)
        for method in ['PDE', 'FSM', 'Brute'] + (['FMM'] if HAVE_SKFMM else []):
            sim = make_sim([64.0, 64.0], [64, 64], band_width=6.0)
            exact, distorted = self._distorted_circle(sim, R, c)
            phi0 = np.stack([distorted, -distorted])
            sim.set_phi(phi0)
            sim.do_reinitialization(method=method)
            phi = sim.get_phi()[0]
            near = np.abs(exact) < 1.0
            band = np.abs(exact) < 4.0
            # The interface must not move and the band must be a distance function
            # First order methods (FSM, FMM) build the first band by linear interpolation
            tol_near = 0.15 if method in ('PDE', 'Brute') else 0.25
            self.assertLess(np.max(np.abs(phi[near] - exact[near])), tol_near, msg=method)
            self.assertLess(np.max(np.abs(phi[band] - exact[band])), 0.35, msg=method)


class test_evolution(unittest.TestCase):

    def test_time_schemes_converge_at_their_order(self):
        # A circle evolved to t = 8 on a fixed grid with dt = 0.2, 0.1 and 0.05. The differences
        # between the fields of successive step sizes fall as dt^p, p = 1, 2 and 3
        def run(scheme, dt):
            sim = make_sim([48.0, 48.0], [48, 48], update_scheme=scheme, dtime=dt, band_width=None)
            x, y = sim.get_meshgrid()
            f = 12.0 - np.sqrt((x - 24.2) ** 2 + (y - 23.9) ** 2)
            sim.set_phi(np.stack([f, -f]))
            for _ in range(int(round(8.0 / dt))):
                sim.do_step_update()
            self.assertEqual(sim.get_update_scheme(), scheme)
            return sim.get_phi()[0]
        for scheme, p in (('Euler', 1.0), ('RK2', 2.0), ('RK3', 3.0)):
            u = [run(scheme, dt) for dt in (0.2, 0.1, 0.05)]
            e1, e2 = np.max(np.abs(u[0] - u[1])), np.max(np.abs(u[1] - u[2]))
            if TEST_DTYPE == torch.float32 and scheme == 'RK3':
                # The finer difference is at the rounding level of single precision
                self.assertLess(e2, 1.0e-4)
                continue
            order = np.log2(e1 / e2)
            self.assertGreater(order, p - 0.25, msg=scheme)
            self.assertLess(order, p + 0.4, msg=scheme)

    def test_option_names_ignore_case(self):
        sim = make_sim([16.0, 16.0], [16, 16], update_scheme='rk3', contact_condition='pinned',
                       curvature_form='laplacian', anisotropy_form='STIFFNESS')
        self.assertEqual(sim.get_update_scheme(), 'RK3')
        self.assertEqual(sim._contact_condition, 'Pinned')
        self.assertEqual(sim._curvature_form, 'Laplacian')
        self.assertEqual(sim._anisotropy_form, 'Stiffness')
        with self.assertRaises(ValueError):
            sim.set_curvature_form('Partial')
        self.assertEqual(make_sim([8.0, 8.0, 8.0], [8, 8, 8], anisotropy_form='Stiffness')._anisotropy_form, 'Stiffness')
        sim.set_contact_condition(None)
        self.assertEqual(sim._contact_condition, 'None')
        with self.assertRaises(ValueError):
            sim.set_update_scheme('RK4')
        with self.assertRaises(ValueError):
            sim.set_contact_condition('Robin')
        with self.assertRaises(ValueError):
            make_sim([16.0, 16.0], [16, 16], device_type='TPU')

    def test_shrinking_circle(self):
        # Area of a shrinking circle decreases at the rate 2 pi mu gamma.
        # Reinitialization every 20 steps, see the notes in do_reinitialization().
        sim = make_sim([64.0, 64.0], [64, 64], interface_mobility=1.0, interface_energy=1.0, curvature_form='Full')
        labels = sim.do_sphere_labels(16.0, center=(32.1, 31.7))
        sim.set_phi(sim.do_sdf(labels))
        times, areas = [], []
        while sim.get_time() < 40.0:
            sim.do_step_update()
            sim.do_interaction_correction()
            if sim.get_step() % 20 == 0:
                sim.do_reinitialization()
                times.append(sim.get_time())
                areas.append(sim.get_smooth_area(sim.get_phi()[0]))
        rate = np.polyfit(times, areas, 1)[0]
        self.assertLess(abs(rate / (-2.0 * np.pi) - 1.0), 0.02)

    def test_shrinking_sphere(self):
        # R^2 = R0^2 - 4 mu gamma t for a sphere
        sim = make_sim([40.0, 40.0, 40.0], [40, 40, 40], curvature_form='Full')
        R0 = 12.0
        labels = sim.do_sphere_labels(R0, center=(20.2, 19.7, 20.4))
        sim.set_phi(sim.do_sdf(labels))
        V0 = sim.get_smooth_volume(sim.get_phi()[0])
        t_end = 10.0
        while sim.get_time() < t_end:
            sim.do_step_update()
            sim.do_interaction_correction()
            if sim.get_step() % 20 == 0:
                sim.do_reinitialization()
        sim.do_reinitialization()
        V = sim.get_smooth_volume(sim.get_phi()[0])
        # Compare the change of R^2, using the measured initial volume as reference
        R2_0 = (3.0 * V0 / (4.0 * np.pi)) ** (2.0 / 3.0)
        R2 = (3.0 * V / (4.0 * np.pi)) ** (2.0 / 3.0)
        rate = (R2_0 - R2) / sim.get_time()
        self.assertLess(abs(rate / 4.0 - 1.0), 0.05)

    def test_field_batches_give_identical_results(self):
        results = []
        for batch in (None, 1, 3):
            sim = make_sim([48.0, 48.0], [48, 48], use_coloring=False, field_batch_size=batch)
            labels = sim.do_voronoi_labels(7, seed=4)
            sim.set_phi(sim.do_sdf(labels, immobile_ids=[5]))
            for _ in range(20):
                sim.do_step_update()
                sim.do_interaction_correction()
            sim.do_reinitialization()
            results.append(sim.get_phi())
        tol = 1.0e-12 if TEST_DTYPE == torch.float64 else 1.0e-5
        self.assertLess(np.max(np.abs(results[1] - results[0])), tol)
        self.assertLess(np.max(np.abs(results[2] - results[0])), tol)

    def test_immobile_domain_is_unchanged(self):
        sim = make_sim([48.0, 48.0], [48, 48])
        labels = sim.do_voronoi_labels(6, seed=3)
        x, y = sim.get_meshgrid()
        particle = (x - 24.0) ** 2 + (y - 24.0) ** 2 < 16.0
        labels[particle] = 99
        phi = sim.do_sdf(labels, immobile_ids=[99])
        sim.set_phi(phi)
        k = sim.get_domain_field()[sim.get_domain_ids() == 99][0]
        before = sim.get_phi()[k].copy()
        for _ in range(5):
            sim.do_step_update()
            sim.do_interaction_correction()
            sim.do_reinitialization()
        self.assertTrue(np.array_equal(sim.get_phi()[k], before))


class test_interaction_correction(unittest.TestCase):

    def test_mbo_removes_overlap(self):
        sim = make_sim([32.0, 32.0], [32, 32], band_width=None)
        x, y = sim.get_meshgrid()
        # Two half planes that overlap by 2 cells, a third region that leaves a void
        phi = np.stack([17.0 - x, x - 15.0, -np.abs(y - 16.0) - 1.0])
        sim.set_phi(phi)
        res = sim.do_interaction_correction(report=True)
        self.assertGreater(res['overlap_before'], 0.0)
        self.assertEqual(res['overlap_after'], 0.0)
        res = sim.do_interaction_correction(method='Losasso', report=True)
        self.assertEqual(res['overlap_after'], 0.0)

    def test_source_corrections_keep_partition(self):
        # The 'Source' and 'Lagrange' corrections act through source terms and must
        # keep voids and overlaps small during grain growth
        for method in ('SOURCE', 'LAGRANGE'):
            sim = make_sim([64.0, 64.0], [64, 64], correction_method=method)
            sim.set_phi(sim.do_sdf(sim.do_voronoi_labels(20, seed=6)))
            while sim.get_time() < 50.0:
                sim.do_step_update()
                sim.do_interaction_correction()
                if sim.get_step() % 20 == 0:
                    sim.do_reinitialization()
            void, overlap = sim.get_void_overlap()
            # Without any correction about 95 percent of this domain is void at t = 50. One
            # global Lagrange multiplier leaves small voids at junctions (Zhao et al. 1996).
            self.assertLess(void + overlap, 0.01 if method == 'SOURCE' else 0.03, msg=method)


class test_interface_properties(unittest.TestCase):

    def test_pair_function_evaluated_per_pair(self):
        # A function that ignores the normal is evaluated once per pair of domains, with the same result
        sim = make_sim([8.0, 8.0], [8, 8])
        rng = np.random.default_rng(3)
        a, b = rng.integers(1, 30, 500), rng.integers(1, 30, 500)
        n = rng.normal(size=(500, 2))
        calls = []
        def energy(da, db, normal):
            calls.append(len(da))
            return 1.0 + 0.01 * np.minimum(da, db) + 0.001 * np.maximum(da, db)
        def inclined(da, db, normal):
            return 1.0 + 0.1 * normal[:, 0]
        self.assertTrue(np.array_equal(sim._eval_pair_function(energy, a, b, n), energy(a, b, n)))
        self.assertLessEqual(calls[0], 29 * 29)
        self.assertTrue(np.array_equal(sim._eval_pair_function(inclined, a, b, n), inclined(a, b, n)))
        self.assertTrue(pylset._reads_argument(inclined, 2))
        self.assertFalse(pylset._reads_argument(energy, 2))
        self.assertTrue(pylset._reads_argument(lambda *args: 1.0, 2))

    def test_misorientation_and_property_functions(self):
        sim = make_sim([8.0, 8.0, 8.0], [8, 8, 8])
        def rz(t):
            return np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
        theta = sim.get_misorientation_angle(np.array([rz(0.1)]), np.array([rz(0.1 + np.radians(80.0))]))
        self.assertAlmostEqual(float(np.degrees(theta[0])), 10.0, places=6)    # 80 degrees about <001> is 10 with cubic symmetry
        theta2 = sim.get_misorientation_angle(np.array([0.1]), np.array([0.1 + np.radians(80.0)]), symmetry=4)
        self.assertAlmostEqual(float(np.degrees(theta2[0])), 10.0, places=6)
        theta3 = sim.get_misorientation_angle(np.array([0.1]), np.array([0.1 + np.radians(80.0)]))   # default 'cubic' in 2D
        self.assertAlmostEqual(float(np.degrees(theta3[0])), 10.0, places=6)
        g = sim.get_read_shockley_energy(np.radians([5.0, 15.0, 40.0]))
        self.assertAlmostEqual(float(g[1]), 1.0)
        self.assertAlmostEqual(float(g[2]), 1.0)
        self.assertLess(float(g[0]), 1.0)
        m = sim.get_sigmoidal_mobility(np.radians([1.0, 40.0]))
        self.assertLess(float(m[0]), 0.01)
        self.assertGreater(float(m[1]), 0.999)

    def test_disorientation(self):
        # Angle and axis against a brute force search over both crystal symmetries and the switching symmetry
        sim = make_sim([8.0, 8.0, 8.0], [8, 8, 8])
        S = sim.get_cubic_symmetry_operators()
        rng = np.random.default_rng(4)
        q = rng.normal(size=(40, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
        w, x, y, z = q.T
        g = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                      np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                      np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
        ga, gb = g[:20], g[20:]
        theta, axis = sim.get_disorientation(ga, gb)
        self.assertLess(np.abs(theta - sim.get_misorientation_angle(ga, gb)).max(), 1e-12)
        for i in range(20):
            D = ga[i] @ gb[i].T
            cands = np.array([S1 @ X @ S2.T for X in (D, D.T) for S1 in S for S2 in S])
            tr = np.trace(cands, axis1=1, axis2=2)
            self.assertAlmostEqual(theta[i], np.arccos((tr.max() - 1) / 2), places=10)
            best = cands[tr > tr.max() - 1e-9]
            ax = np.stack([best[:, 2, 1] - best[:, 1, 2], best[:, 0, 2] - best[:, 2, 0], best[:, 1, 0] - best[:, 0, 1]], 1)
            ax /= np.linalg.norm(ax, axis=1, keepdims=True)
            self.assertLess(np.abs(ax - axis[i]).max(axis=1).min(), 1e-9)     # the axis is one of the equivalents
        self.assertTrue(np.all(axis[:, 0] >= axis[:, 1]) and np.all(axis[:, 1] >= axis[:, 2]) and np.all(axis[:, 2] >= 0))
        # Coherent twin, and the crystal to lab convention
        c, s = 0.5, np.sqrt(3) / 2
        n = np.ones(3) / np.sqrt(3)
        K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
        twin = np.eye(3) + s * K + (1 - c) * K @ K
        t, a = sim.get_disorientation(np.eye(3)[None], twin[None])
        self.assertAlmostEqual(float(np.degrees(t[0])), 60.0, places=8)
        self.assertLess(np.abs(a[0] - n).max(), 1e-9)
        t2 = sim.get_misorientation_angle(np.swapaxes(ga, 1, 2), np.swapaxes(gb, 1, 2), convention='crystal_to_lab')
        self.assertLess(np.abs(t2 - theta).max(), 1e-12)

    def test_neighbor_identification(self):
        sim = make_sim([64.0, 64.0], [64, 64], use_coloring=True)
        labels = sim.do_voronoi_labels(25, seed=5)
        sim.set_phi(sim.do_sdf(labels))
        sim.do_reinitialization()
        nb = sim.get_interface_neighbors()
        pairs = set(map(tuple, sim.get_label_adjacency(labels)))
        correct = np.array([tuple(sorted((a, b))) in pairs for a, b in zip(nb['domain_a'], nb['domain_b'])])
        self.assertGreater(correct.mean(), 0.99)
        self.assertTrue(np.array_equal(labels.reshape(-1)[nb['index']], nb['domain_a']))

    def test_nearest_point_search(self):
        # Jump flooding on the device against the exact distance transform, with periodic
        # wrapping, unequal grid spacings and unsorted points
        from scipy import ndimage as ndi
        rng = np.random.default_rng(7)
        for size, ndiv, bcs in (([60.0, 45.0], [60, 50], ('Periodic', 'Mirror')),
                                ([24.0, 20.0, 39.0], [24, 16, 30], ('Mirror', 'Periodic', 'Periodic'))):
            sim = make_sim(size, ndiv, **{f'bc_{c}': b for c, b in zip('xyz', bcs)})
            index = rng.choice(int(np.prod(ndiv)), 40, replace=False)
            near = sim._get_nearest_index_device(index, slab_points=500).cpu().numpy()
            periodic = [b == 'Periodic' for b in bcs]
            h = np.asarray(sim._ddiv, dtype=float)
            mask = np.ones(int(np.prod(ndiv)), dtype=bool)
            mask[index] = False
            tiled = np.tile(mask.reshape(ndiv), [3 if p else 1 for p in periodic])
            exact = ndi.distance_transform_edt(tiled, sampling=h)[tuple(slice(n, 2 * n) if p else slice(None) for n, p in zip(ndiv, periodic))]
            d = np.array(np.unravel_index(index[near], ndiv)) - np.indices(ndiv)
            for a, (n, p) in enumerate(zip(ndiv, periodic)):
                if p:
                    d[a] = (d[a] + n // 2) % n - n // 2
            dist = np.sqrt(sum((d[a] * h[a]) ** 2 for a in range(len(ndiv))))
            self.assertLess(np.mean(dist > exact + 1e-9), 0.005)
            self.assertLess(np.max(dist - exact), 0.35 * h.max())

    def test_boundary_frames(self):
        # Orientations of two grains in the boundary frame, as taken by GB5DOF and uGBE
        sim = make_sim([8.0, 8.0, 8.0], [8, 8, 8])
        rng = np.random.default_rng(7)
        def rotations(m):
            q = rng.normal(size=(m, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
            w, x, y, z = q.T
            return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                             np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                             np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
        m = 200
        ga, gb = rotations(m), rotations(m)
        n = rng.normal(size=(m, 3)); n /= np.linalg.norm(n, axis=1, keepdims=True)
        P, Q = sim.get_boundary_frame_matrices(ga, gb, n)
        eye = np.broadcast_to(np.eye(3), P.shape)
        self.assertLess(np.abs(P @ np.swapaxes(P, 1, 2) - eye).max(), 1e-12)
        self.assertLess(np.abs(np.linalg.det(Q) - 1.0).max(), 1e-12)
        # The first row of P (Q) is the normal in the frame of crystal a (b)
        self.assertLess(np.abs(P[:, 0, :] - np.einsum('nij,nj->ni', ga, n)).max(), 1e-12)
        self.assertLess(np.abs(Q[:, 0, :] - np.einsum('nij,nj->ni', gb, n)).max(), 1e-12)
        # A model of the boundary must not change with a rotation of the lab frame
        def model(P, Q):
            return np.sum(P[:, 0, :] ** 4, axis=1) + 0.5 * np.sum(Q[:, 0, :] ** 4, axis=1) + 0.1 * np.einsum('nji,nji->n', P, Q)
        R = rotations(1)[0]
        P2, Q2 = sim.get_boundary_frame_matrices(ga @ R.T, gb @ R.T, n @ R.T)
        self.assertLess(np.abs(model(P2, Q2) - model(P, Q)).max(), 1e-12)
        # Torch and numpy agree
        Pt, Qt = sim.get_boundary_frame_matrices(torch.as_tensor(ga), torch.as_tensor(gb), torch.as_tensor(n))
        self.assertLess(max(np.abs(Pt.numpy() - P).max(), np.abs(Qt.numpy() - Q).max()), 1e-12)
        # Lookup by domain ID, and the crystal to lab convention
        sim.set_phi(sim.do_sdf(np.repeat(np.arange(4), 128).reshape(8, 8, 8)))
        g4 = rotations(4)
        sim.set_domain_orientations(np.swapaxes(g4, 1, 2), convention='crystal_to_lab')
        self.assertLess(np.abs(sim.get_domain_orientations() - g4).max(), 1e-15)
        ids_a, ids_b = np.array([0, 1, 3]), np.array([2, 0, 1])
        Pd, Qd = sim.get_boundary_frames(ids_a, ids_b, n[:3])
        Pd_t, _ = sim.get_boundary_frames(torch.as_tensor(ids_a), torch.as_tensor(ids_b), torch.as_tensor(n[:3]))
        self.assertLess(np.abs(Pd[:, 0, :] - np.einsum('nij,nj->ni', g4[ids_a], n[:3])).max(), 1e-12)
        self.assertLess(np.abs(Pd_t.numpy() - Pd).max(), 1e-12)
        with self.assertRaises(ValueError):
            sim.set_domain_orientations(2.0 * g4)

    def test_symmetric_interface_normal(self):
        # The normal at interface points is that of phi_a - phi_b, the same from both sides
        sim = make_sim([64.0, 64.0], [64, 64])
        c = np.array([32.3, 31.6])
        sim.do_sdf(sim.do_sphere_labels(18.0, center=c))              # registers the two domains
        x, y = sim.get_meshgrid()
        d = 18.0 - np.hypot(x - c[0], y - c[1])                       # exact signed distance
        sim.set_phi(np.stack([d, -d])[sim.get_domain_field()])
        nb = sim.get_interface_neighbors()
        pts = np.stack([x.reshape(-1)[nb['index']], y.reshape(-1)[nb['index']]], axis=1) - c
        radial = pts / np.linalg.norm(pts, axis=1, keepdims=True)
        sign = np.where(nb['domain_a'] == 1, 1.0, -1.0)[:, None]        # from the disk outward, or inward
        err = np.linalg.norm(nb['normal'] - sign * radial, axis=1)
        self.assertLess(err.max(), 0.02)

    def test_energy_function_on_device(self):
        # A function called with device tensors gives the same fields as with numpy arrays
        sim = make_sim([24.0, 24.0, 24.0], [24, 24, 24])
        labels = sim.do_voronoi_labels(6, seed=2)
        sim.set_phi(sim.do_sdf(labels))
        rng = np.random.default_rng(1)
        q = rng.normal(size=(6, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
        w, x, y, z = q.T
        g = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                      np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                      np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
        sim.set_domain_orientations(g)
        def energy_np(a, b, n):
            P, Q = sim.get_boundary_frames(a, b, n)
            return 0.8 + 0.1 * np.sum(P[:, 0, :] ** 4 + Q[:, 0, :] ** 4, axis=1)
        def energy_t(a, b, n):
            self.assertIsInstance(a, torch.Tensor)
            self.assertEqual(n.device.type, sim.get_device().type)
            P, Q = sim.get_boundary_frames(a, b, n)
            return 0.8 + 0.1 * torch.sum(P[:, 0, :] ** 4 + Q[:, 0, :] ** 4, dim=1)
        sim.set_interface_energy(energy_np)
        sim.do_property_update()
        e_np = sim.get_interface_energy().copy()
        sim.set_interface_energy(energy_t, on_device=True)
        sim.do_property_update()
        self.assertLess(np.abs(sim.get_interface_energy() - e_np).max(), 1e-12)
        self.assertGreater(e_np.max() - e_np.min(), 0.01)

    def test_pair_energy_function(self):
        # An energy of 2 given as a function of the grain pair doubles the area rate
        sim = make_sim([64.0, 64.0], [64, 64], interface_energy=lambda a, b, n: np.full(len(a), 2.0))
        sim.set_phi(sim.do_sdf(sim.do_sphere_labels(16.0, center=(32.1, 31.7))))
        times, areas = [], []
        while sim.get_time() < 20.0:
            sim.do_step_update()
            sim.do_interaction_correction()
            if sim.get_step() % 20 == 0:
                sim.do_reinitialization()
                sim.do_property_update()
                times.append(sim.get_time())
                areas.append(sim.get_smooth_area(sim.get_phi()[0]))
        self.assertLess(abs(np.polyfit(times, areas, 1)[0] / (-4.0 * np.pi) - 1.0), 0.02)

    @staticmethod
    def t_junction(L, R, **kwargs):
        # Grain 1 on top, grains 2 and 3 below, energy 1/R of the boundary 2|3 and 1 of the others
        H = int(1.25 * L)
        energy = lambda a, b, n: np.where(np.minimum(a, b) == 2, 1.0 / R, 1.0)
        sim = make_sim([float(L), float(H)], [L, H], bc_x='Mirror', bc_y='Mirror', interface_energy=energy,
                       correction_method='SOURCE', **kwargs)
        x, y = sim.get_meshgrid()
        sim.set_phi(sim.do_sdf(np.where(y > 0.75 * H, 1, np.where(x < L / 2, 2, 3))))
        return sim

    def test_junction_weights(self):
        # Domain energies e1 = 1 - 1/(2R) and e2 = e3 = 1/(2R) give the weight ratio w1/w2 = 1/(2R - 1)
        R = 2.0
        sim = self.t_junction(32, R)
        sim.do_property_update()
        jw = sim.get_junction_weights()
        x, y = sim.get_meshgrid()
        d = np.hypot(x.reshape(-1)[jw['index']] - 16.0, y.reshape(-1)[jw['index']] - 30.0)
        i = np.argmin(d)
        w = dict(zip(jw['domain'][i], jw['weight'][i]))
        self.assertAlmostEqual(w[2], w[3], places=9)
        self.assertLess(abs(w[1] / w[2] - 1.0 / (2.0 * R - 1.0)), 0.05)
        # Equal energies give unit weights
        sim = self.t_junction(32, 1.0)
        sim.do_property_update()
        self.assertTrue(np.allclose(sim.get_junction_weights()['weight'], 1.0))

    def test_traveling_t_junction(self):
        # The T junction travels with v = mu gamma (pi - chi)/L, chi = 2 arccos(1/(2R)) (Garcke et al. 1999).
        # Without the junction weights the energy of the boundary 2|3 is hardly felt (v about 0.55 of exact).
        L, R = 32, 0.6
        v_exact = (np.pi - 2.0 * np.arccos(1.0 / (2.0 * R))) / L
        ratios = []
        for weighting in (True, False):
            sim = self.t_junction(L, R, junction_weighting=weighting)
            times, yj = [], []
            while sim.get_time() < 180.0:
                sim.do_step_update()
                if sim.get_step() % 20 == 0:
                    sim.do_reinitialization()
                    sim.do_property_update()
                    if sim.get_time() > 90.0:
                        phi = sim.get_phi()
                        col = (phi[0] - np.maximum(phi[1], phi[2]))[L // 2]
                        i = np.flatnonzero((col[:-1] <= 0) & (col[1:] > 0))[-1]
                        times.append(sim.get_time())
                        yj.append(i + 0.5 - col[i] / (col[i + 1] - col[i]))
            ratios.append(-np.polyfit(times, yj, 1)[0] / v_exact)
        self.assertLess(abs(ratios[0] - 1.0), 0.15)
        self.assertLess(ratios[1], 0.7)

    def test_inclination_dependent_stiffness(self):
        # gamma = 1 + eps cos(4 theta) gives the stiffness 1 - 15 eps cos(4 theta). A
        # shrinking circle stays larger along the axes (low stiffness) than along
        # the diagonals, and its area rate stays -2 pi mu gamma0.
        energy = lambda a, b, n: 1.0 + 0.04 * np.cos(4.0 * np.arctan2(n[:, 1], n[:, 0]))
        sim = make_sim([96.0, 96.0], [96, 96], interface_energy=energy, anisotropy_form='Stiffness')
        c0 = np.array([48.2, 47.9])
        sim.set_phi(sim.do_sdf(sim.do_sphere_labels(30.0, center=c0)))
        times, areas = [], []
        while sim.get_time() < 200.0:
            sim.do_step_update()
            sim.do_interaction_correction()
            if sim.get_step() % 20 == 0:
                sim.do_reinitialization()
                sim.do_property_update()
                times.append(sim.get_time())
                areas.append(sim.get_smooth_area(sim.get_phi()[0]))
        self.assertLess(abs(np.polyfit(times, areas, 1)[0] / (-2.0 * np.pi) - 1.0), 0.02)
        from skimage import measure
        c = max(measure.find_contours(sim.get_phi()[0], 0.0), key=len) + 0.5 - c0
        r = np.linalg.norm(c, axis=1)
        th = np.degrees(np.arctan2(c[:, 1], c[:, 0])) % 90.0
        self.assertGreater(r[(th < 5) | (th > 85)].mean() - r[np.abs(th - 45.0) < 5].mean(), 1.0)

    def test_stiffness_flow_term(self):
        # With Gamma = P (or the identity) the stiffness term is the curvature flow term
        sim = make_sim([24.0, 24.0, 24.0], [24, 24, 24])
        x = [torch.as_tensor(v, dtype=TEST_DTYPE, device=sim.get_device()) for v in sim.get_meshgrid()]
        f = 8.0 - torch.sqrt((x[0] - 12.3) ** 2 + (x[1] - 11.8) ** 2 + (1.3 * (x[2] - 12.1)) ** 2)
        g = sim.get_gradient(f)
        norm = torch.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
        n = [gi / norm for gi in g]
        proj = torch.stack([1 - n[0] ** 2, 1 - n[1] ** 2, 1 - n[2] ** 2, -n[0] * n[1], -n[0] * n[2], -n[1] * n[2]])
        ident = torch.stack([torch.ones_like(f)] * 3 + [torch.zeros_like(f)] * 3)
        ref = sim.get_curvature_flow_term(f)
        tol = 1.0e-10 if TEST_DTYPE == torch.float64 else 1.0e-4
        for gam in (proj, ident):
            self.assertLess(float(torch.max(torch.abs(sim.get_stiffness_flow_term(f, gam) - ref))), tol)

    def test_wulff_shape_3d(self):
        # gamma = 1 + eps (nx^4 + ny^4 + nz^4) and mu = gamma: a Wulff shape of size r has
        # weighted mean curvature 2/r, so it shrinks self-similarly with r^2 = r0^2 - 4 t.
        eps = 0.2
        gamma = lambda a, b, n: 1.0 + eps * np.sum((n / np.linalg.norm(n, axis=1, keepdims=True)) ** 4, axis=1)
        i = np.arange(6000) + 0.5
        z = 1.0 - 2.0 * i / i.size
        az = np.pi * (1.0 + 5 ** 0.5) * i
        nk = np.stack([np.sqrt(1 - z * z) * np.cos(az), np.sqrt(1 - z * z) * np.sin(az), z], axis=1)
        nk = nk / gamma(None, None, nk)[:, None]
        gauge = lambda p: np.max(p @ nk.T, axis=1)          # Wulff shape of size r is gauge <= r
        w = nk / np.linalg.norm(nk, axis=1, keepdims=True)
        vol_unit = 4.0 * np.pi * np.mean(gauge(w) ** -3.0) / 3.0
        sim = make_sim([48.0, 48.0, 48.0], [48, 48, 48], anisotropy_form='Stiffness')
        c0 = np.array([24.2, 23.9, 24.1])
        p = np.stack([v.ravel() for v in sim.get_meshgrid()], axis=1) - c0
        sim.set_phi(sim.do_sdf(np.where(gauge(p) <= 15.0, 1, 2).reshape(48, 48, 48)))
        sim.set_interface_energy(gamma)
        sim.set_interface_mobility(gamma)
        times, r2 = [], []
        while sim.get_time() < 24.0:
            sim.do_step_update()
            sim.do_interaction_correction()
            if sim.get_step() % 20 == 0:
                sim.do_reinitialization()
                sim.do_property_update()
                if sim.get_time() > 4.0:
                    times.append(sim.get_time())
                    r2.append((sim.get_smooth_volume(sim.get_phi()[0]) / vol_unit) ** (2.0 / 3.0))
        self.assertLess(abs(np.polyfit(times, r2, 1)[0] / -4.0 - 1.0), 0.03)
        from skimage import measure
        verts = measure.marching_cubes(sim.get_phi()[0], 0.0)[0] + 0.5 - c0     # cell centered grid points
        g = gauge(verts)
        self.assertLess(np.std(g) / np.mean(g), 0.01)

    def test_neumann_contact_angle(self):
        # A grain boundary meeting an immobile substrate turns to 90 degrees
        angles = {}
        for cc in ('Neumann', 'None'):
            sim = make_sim([48.0, 32.0], [48, 32], bc_x='Mirror', bc_y='Mirror', contact_condition=cc)
            x, y = sim.get_meshgrid()
            labels = np.where(x < 18.0 + (y - 8.0) * 0.6, 1, 2)
            labels[y < 8.0] = 99
            sim.set_phi(sim.do_sdf(labels, immobile_ids=[99]))
            while sim.get_time() < 150.0:
                sim.do_step_update()
                sim.do_interaction_correction()
                if sim.get_step() % 20 == 0:
                    sim.do_reinitialization()
            phi1 = sim.get_phi()[0]
            xs = []
            for j in (8, 12):
                row = phi1[:, j]
                i = np.flatnonzero((row[:-1] > 0) & (row[1:] <= 0))[0]
                xs.append(i + 0.5 + row[i] / (row[i] - row[i + 1]))
            angles[cc] = 90.0 - np.degrees(np.arctan((xs[1] - xs[0]) / 4.0))
        self.assertGreater(angles['Neumann'], 87.0)
        self.assertLess(angles['None'], angles['Neumann'] - 3.0)

    def test_pinned_contact(self):
        # Boundaries pinned where they meet immobile walls: a tilted straight boundary
        # stays and a curved one relaxes to the straight segment between its ends
        def crossing(row, x):
            i = np.flatnonzero((row[:-1] > 0) & (row[1:] <= 0))[0]
            return x[i] + row[i] / (row[i] - row[i + 1])
        for shape, tol in (('tilted', 0.35), ('bump', 0.15)):
            sim = make_sim([48.0, 32.0], [48, 32], bc_x='Mirror', bc_y='Mirror', contact_condition='Pinned')
            x, y = sim.get_meshgrid()
            if shape == 'tilted':
                xl = 16.0 + (y - 4.0) * 16.0 / 24.0
            else:
                xl = 24.0 + 6.0 * np.sin(np.pi * np.clip(y - 4.0, 0.0, 24.0) / 24.0)
            grains = np.where(x < xl, 1, 2)
            labels = np.where((y < 4.0) | (y > 28.0), 99, grains)
            sim.set_phi(sim.do_sdf(labels, immobile_ids=[99], pinned_labels=grains))
            wall = sim.get_phi()[:2][:, (y < 4.0) | (y > 28.0)].copy()
            while sim.get_time() < 300.0:
                sim.do_step_update()
                if sim.get_step() % 20 == 0:
                    sim.do_reinitialization()
                    sim.do_interaction_correction()
                    sim.do_reinitialization()
            phi = sim.get_phi()
            for j in (6, 10, 16, 22, 26):
                target = 16.0 + (y[0, j] - 4.0) * 16.0 / 24.0 if shape == 'tilted' else 24.0
                self.assertAlmostEqual(crossing((phi[0] - phi[1])[:, j], x[:, 0]), target, delta=tol, msg=shape)
            self.assertTrue(np.array_equal(phi[:2][:, (y < 4.0) | (y > 28.0)], wall))


class test_stored_energy(unittest.TestCase):

    @staticmethod
    def advance(sim, t_end, method='MBO', record=None):
        out = []
        while sim.get_time() < t_end:
            sim.do_step_update()
            if sim.get_step() % 20 == 0:
                if method == 'MBO':
                    sim.do_reinitialization()
                    sim.do_interaction_correction()
                sim.do_reinitialization()
                sim.do_property_update()
                if record is not None:
                    out.append((sim.get_time(), record(sim)))
        return out

    def test_flat_boundary_speed(self):
        # A flat boundary moves into the domain with the higher stored energy at speed mu dE
        for method in ('MBO', 'Source'):
            sim = make_sim([48.0, 8.0], [48, 8], bc_x='Mirror', correction_method=method)
            x, _ = sim.get_meshgrid()
            sim.set_phi(sim.do_sdf(np.where(x < 16.0, 1, 2)))
            sim.set_stored_energy({1: 0.0, 2: 0.05})
            rec = self.advance(sim, 120.0, method, lambda s: s.get_smooth_area(s.get_phi()[0]) / 8.0)
            t, pos = np.array(rec).T
            self.assertAlmostEqual(np.polyfit(t, pos, 1)[0] / 0.05, 1.0, delta=0.01)

    def test_circle_follows_radius_equation(self):
        # dR/dt = mu (dE - gamma / R), circles below and above the critical radius gamma / dE
        from scipy.integrate import solve_ivp
        for R0, dE in ((14.0, 0.05), (14.0, 0.1)):
            sim = make_sim([64.0, 64.0], [64, 64])
            sim.set_phi(sim.do_sdf(sim.do_sphere_labels(R0)))
            sim.set_stored_energy({1: 0.0, 2: dE})
            r0 = np.sqrt(sim.get_smooth_area(sim.get_phi()[0]) / np.pi)
            rec = self.advance(sim, 60.0, record=lambda s: np.sqrt(s.get_smooth_area(s.get_phi()[0]) / np.pi))
            t, r = np.array(rec).T
            exact = solve_ivp(lambda _, y: [dE - 1.0 / y[0]], [0.0, t[-1]], [r0], t_eval=t, rtol=1e-9).y[0]
            self.assertLess(np.max(np.abs(r - exact)), 0.3)
            self.assertEqual(np.sign(r[-1] - r0), np.sign(R0 - 1.0 / dE))

    def test_coloring_gives_same_volumes(self):
        volumes = []
        for coloring in (False, True):
            sim = make_sim([64.0, 64.0], [64, 64], use_coloring=coloring)
            labels = sim.do_voronoi_labels(16, seed=2)
            sim.set_phi(sim.do_sdf(labels))
            rng = np.random.default_rng(0)
            sim.set_stored_energy({int(d): float(rng.uniform(0.0, 0.1)) for d in sim.get_domain_ids()})
            self.advance(sim, 40.0)
            volumes.append(sim.get_domain_volumes())
        common = set(volumes[0]) & set(volumes[1])
        self.assertEqual(len(common), len(volumes[0]))
        diff = max(abs(volumes[0][d] - volumes[1][d]) for d in common)
        self.assertLess(diff, 0.01 * 64 * 64 / 16)

    def test_immobile_domain_is_not_consumed(self):
        sim = make_sim([48.0, 16.0], [48, 16], bc_x='Mirror')
        x, _ = sim.get_meshgrid()
        labels = np.where(x < 24.0, 1, 99)
        sim.set_phi(sim.do_sdf(labels, immobile_ids=[99]))
        sim.set_stored_energy({1: 0.0, 99: 1.0})
        before = sim.get_domain_volumes()
        self.advance(sim, 20.0)
        after = sim.get_domain_volumes()
        self.assertEqual(after[99], before[99])
        self.assertLess(abs(after[1] - before[1]), 0.5 * 16)


class test_add_domain(unittest.TestCase):

    def test_add_domain_2d(self):
        for coloring in (False, True):
            sim = make_sim([128.0, 128.0], [128, 128], use_coloring=coloring)
            sim.set_phi(sim.do_sdf(sim.do_voronoi_labels(30, seed=3)))
            n_fields = sim.get_phi().shape[0]
            centers = [[20.0, 20.0], [90.0, 70.0], [2.0, 126.0]]  # the last one wraps across the corner
            ids = sim.add_domain(centers, 6.0)
            self.assertEqual(ids.tolist(), [31, 32, 33])
            vol = sim.get_domain_volumes()
            for d in ids:
                self.assertAlmostEqual(vol[int(d)] / (np.pi * 36.0), 1.0, delta=0.03)
            self.assertEqual(sim.get_void_overlap()[0], 0.0)
            self.assertAlmostEqual(sum(vol.values()), 128.0 * 128.0)
            fields = sim.get_domain_field()[-3:]
            if coloring:
                self.assertTrue((fields < n_fields).any())  # a free existing field is reused
            else:
                self.assertEqual(sim.get_phi().shape[0], n_fields + 3)

    def test_add_domain_errors(self):
        sim = make_sim([64.0, 64.0], [64, 64], bc_x='Mirror', bc_y='Mirror')
        x, _ = sim.get_meshgrid()
        sim.set_phi(sim.do_sdf(np.where(x < 48.0, 1, 2), immobile_ids=[2]))
        for coords, radius in (([[20.0, 20.0], [25.0, 20.0]], 4.0), ([[20.0, 20.0, 5.0]], 4.0),
                               ([[70.0, 20.0]], 4.0), ([[46.0, 20.0]], 4.0), ([[20.0, 20.0]], 0.0)):
            with self.assertRaises(ValueError):
                sim.add_domain(coords, radius)
        self.assertEqual(sim.get_domain_ids().tolist(), [1, 2])

    def test_nucleus_follows_radius_equation(self):
        # A nucleus added to a matrix with stored energy grows as dR/dt = mu (dE - gamma / R)
        from scipy.integrate import solve_ivp
        sim = make_sim([64.0, 64.0], [64, 64])
        sim.set_phi(sim.do_sdf(np.ones((64, 64), dtype=np.int32)))
        dE = 0.1
        nucleus = int(sim.add_domain([32.0, 32.0], 14.0)[0])
        sim.set_stored_energy({1: dE, nucleus: 0.0})
        k = int(sim.get_domain_field()[-1])
        r0 = np.sqrt(sim.get_smooth_area(sim.get_phi()[k]) / np.pi)
        self.assertAlmostEqual(r0, 14.0, delta=0.1)
        rec = test_stored_energy.advance(sim, 60.0, record=lambda s: np.sqrt(s.get_smooth_area(s.get_phi()[k]) / np.pi))
        t, r = np.array(rec).T
        exact = solve_ivp(lambda _, y: [dE - 1.0 / y[0]], [0.0, t[-1]], [r0], t_eval=t, rtol=1e-9).y[0]
        self.assertLess(np.max(np.abs(r - exact)), 0.3)

    def test_add_domain_3d(self):
        sim = make_sim([40.0, 40.0, 40.0], [40, 40, 40])
        sim.set_phi(sim.do_sdf(sim.do_voronoi_labels(6, seed=1)))
        sim.set_domain_orientations(np.tile(np.eye(3), (6, 1, 1)))
        with self.assertRaises(ValueError):
            sim.add_domain([[1.0, 1.0, 1.0]], 8.0)  # orientations are required
        d = int(sim.add_domain([[1.0, 1.0, 1.0]], 8.0, orientations=np.eye(3)[None])[0])
        k = int(sim.get_domain_field()[-1])
        self.assertAlmostEqual(sim.get_smooth_volume(sim.get_phi()[k]) / (4.0 / 3.0 * np.pi * 512.0), 1.0, delta=0.02)
        self.assertEqual(sim.get_domain_orientations().shape, (7, 3, 3))
        self.assertGreater(sim.get_domain_volumes()[d], 0.95 * 4.0 / 3.0 * np.pi * 512.0)


class test_coloring(unittest.TestCase):

    def test_coloring_is_valid(self):
        sim = make_sim([64.0, 64.0], [64, 64])
        labels = sim.do_voronoi_labels(40, seed=1)
        for sep in (1, 2):
            ids, field = sim.do_coloring(labels, separation=sep)
            col = dict(zip(ids, field))
            pairs = sim.get_label_adjacency(labels)
            for a, b in pairs:
                self.assertNotEqual(col[a], col[b])
            self.assertLess(field.max() + 1, len(ids))
        # Neighbors of neighbors are separated for separation 2
        neighbors = {i: set() for i in ids}
        for a, b in pairs:
            neighbors[a].add(b)
            neighbors[b].add(a)
        for a in ids:
            for b in neighbors[a]:
                for c in neighbors[b]:
                    if c != a:
                        self.assertNotEqual(col[a], col[c])

    def test_colored_domain_map(self):
        sim = make_sim([64.0, 64.0], [64, 64], use_coloring=True)
        labels = sim.do_voronoi_labels(30, seed=2)
        phi = sim.do_sdf(labels)
        self.assertLess(phi.shape[0], 30)
        sim.set_phi(phi)
        self.assertTrue(np.array_equal(sim.get_domain_map(), labels))

    def test_recoloring_transfer_is_exact(self):
        # Moving domains between fields must keep each domain's signed distance values
        ref = make_sim([64.0, 64.0], [64, 64], use_coloring=False)
        col = make_sim([64.0, 64.0], [64, 64], use_coloring=True, coloring_separation=1)
        labels = ref.do_voronoi_labels(30, seed=11)
        phi_ref = ref.do_sdf(labels)
        col.set_phi(col.do_sdf(labels))
        moved = col.do_recoloring(separation=2, reinitialize=False)
        self.assertGreater(moved, 0)
        phi_col = col.get_phi()
        field = dict(zip(col.get_domain_ids(), col.get_domain_field()))
        for i, d in enumerate(ref.get_domain_ids()):
            near = np.abs(phi_ref[i]) < 3.0
            self.assertLess(np.max(np.abs(phi_col[field[d]][near] - phi_ref[i][near])), EXACT_TOL, msg=f'domain {d}')
        self.assertTrue(np.array_equal(col.get_domain_map(), labels))

    def test_recoloring_prevents_coalescence(self):
        # Start from an insufficient coloring and recolor during grain growth.
        # get_domain_map() warns if domains sharing a field have coalesced.
        sim = make_sim([64.0, 64.0], [64, 64], use_coloring=True, coloring_separation=1)
        labels = sim.do_voronoi_labels(30, seed=11)
        sim.set_phi(sim.do_sdf(labels))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            moved = sim.do_recoloring(separation=2)
            while sim.get_time() < 150.0:
                sim.do_step_update()
                sim.do_interaction_correction()
                if sim.get_step() % 20 == 0:
                    sim.do_reinitialization()
                    moved += sim.do_recoloring(separation=2)
                    sim.get_domain_map()
        self.assertGreater(moved, 0)
        self.assertNotIn('coalesced', out.getvalue())

    def test_coalescence_is_detected(self):
        # Without recoloring, grains sharing a field eventually merge, which must be reported
        sim = make_sim([64.0, 64.0], [64, 64], use_coloring=True, coloring_separation=1)
        sim.set_phi(sim.do_sdf(sim.do_voronoi_labels(30, seed=11)))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            while sim.get_time() < 150.0:
                sim.do_step_update()
                sim.do_interaction_correction()
                if sim.get_step() % 20 == 0:
                    sim.do_reinitialization()
                    sim.get_domain_map()
        self.assertIn('coalesced', out.getvalue())

    def test_recoloring_without_conflicts_does_nothing(self):
        sim = make_sim([64.0, 64.0], [64, 64], use_coloring=True, coloring_separation=2)
        sim.set_phi(sim.do_sdf(sim.do_voronoi_labels(20, seed=3)))
        phi_before = sim.get_phi()
        self.assertEqual(sim.do_recoloring(separation=2), 0)
        self.assertTrue(np.array_equal(sim.get_phi(), phi_before))

    def test_coloring_around_immobile_domains(self):
        # Grains along an immobile ring may share fields, grains facing each other across a thin
        # immobile plate may not, across a thick one they may
        sim = make_sim([96.0, 96.0], [96, 96], bc_x='Mirror', bc_y='Mirror', band_width=6)
        x, y = sim.get_meshgrid()
        labels = sim.do_voronoi_labels(40, seed=3)
        labels[(x - 48.0) ** 2 + (y - 48.0) ** 2 >= 40.0 ** 2] = 99
        ids, field = sim.do_coloring(labels, separation=2, immobile_ids=[99])
        self.assertLess(int(field[ids != 99].max()) + 1, 14)
        for width, same in ((2, False), (40, True)):
            labels = np.where(x < 28.0, 1, 2)
            labels[(x >= 28.0) & (x < 28.0 + width)] = 3
            ids, field = sim.do_coloring(labels, separation=2, immobile_ids=[3])
            self.assertEqual(field[0] == field[1], same)

    def test_immobile_gets_own_field(self):
        sim = make_sim([32.0, 32.0], [32, 32])
        labels = sim.do_voronoi_labels(10, seed=4)
        ids, field = sim.do_coloring(labels, immobile_ids=[3])
        f3 = field[ids == 3][0]
        self.assertEqual(np.sum(field == f3), 1)


class test_advection(unittest.TestCase):

    @staticmethod
    def _translate(scheme, n, periods=1.0):
        # Smooth periodic field translated by a constant velocity, back to its start after one period
        sim = make_sim([1.0, 1.0], [n, n], interface_mobility=0.0, velocity_field=[1.0, 0.5],
                       advection_scheme=scheme, update_scheme='RK3', band_width=None)
        x, y = sim.get_meshgrid()
        f0 = np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
        sim.set_phi(f0[None])
        dt = 0.25 / n * (32.0 / n) ** (2.0 / 3.0)        # time error below the space error
        steps = int(np.ceil(2.0 * periods / dt))
        sim.set_dtime(2.0 * periods / steps)
        for _ in range(steps):
            sim.do_step_update()
        return np.max(np.abs(sim.get_phi()[0] - f0))

    def test_advection_converges_at_scheme_order(self):
        if TEST_DTYPE == torch.float32:
            self.skipTest('the fifth order errors are below single precision')
        weno = [self._translate('WENO5', n) for n in (32, 64)]
        wenoz = [self._translate('WENO5Z', n) for n in (32, 64)]
        eno = [self._translate('ENO2', n) for n in (32, 64)]
        self.assertGreater(weno[0] / weno[1], 2.0 ** 4.2)
        self.assertGreater(wenoz[0] / wenoz[1], 2.0 ** 4.2)
        self.assertGreater(eno[0] / eno[1], 2.0 ** 1.4)
        self.assertLess(weno[1], 1.0e-3)
        self.assertLess(wenoz[1], 0.5 * weno[1])                # the Z weights are less dissipative

    def test_arrays_are_copied(self):
        sim = make_sim([1.0, 1.0], [24, 24], interface_mobility=0.0, velocity_field=[1.0, 0.0], band_width=None)
        x, _ = sim.get_meshgrid()
        phi = np.sin(2 * np.pi * x)[None].astype(np.float64)
        keep = phi.copy()
        sim.set_phi(phi)
        out = sim.get_phi()
        out_keep = out.copy()
        sim.do_step_update()
        self.assertTrue(np.array_equal(phi, keep))
        self.assertTrue(np.array_equal(out, out_keep))     # get_phi() returns a copy

    def test_compiled_matches_eager(self):
        sim = make_sim([1.0, 1.0, 1.0], [20, 18, 16], bc_y='Mirror')
        g = torch.Generator().manual_seed(1)
        f = sim.to_device(torch.randn((2, 20, 18, 16), generator=g, dtype=torch.float64).cumsum(1) * 0.1)
        vel = [sim.to_device(torch.randn((20, 18, 16), generator=g, dtype=torch.float64)), -0.7, 0.4]
        tol = 1.0e-10 if TEST_DTYPE == torch.float64 else 1.0e-4
        for scheme in ('Upwind', 'ENO2', 'WENO5', 'WENO5Z'):
            sim._use_compile = False
            eager = sim.to_host(sim.get_advection_term(f, vel, scheme))
            sim._use_compile = True
            try:
                compiled = sim.to_host(sim.get_advection_term(f, vel, scheme))
            except Exception as err:
                self.skipTest(f'torch.compile not available: {err}')
            self.assertLess(np.max(np.abs(compiled - eager)) / np.max(np.abs(eager)), tol)

    def test_eager_slabs_match_whole_field(self):
        import pylset_base
        sim = make_sim([1.0, 1.0, 1.0], [20, 18, 16], bc_x='Mirror')
        g = torch.Generator().manual_seed(2)
        f = sim.to_device(torch.randn((2, 20, 18, 16), generator=g, dtype=torch.float64).cumsum(2) * 0.1)
        vel = [sim.to_device(torch.randn((20, 1, 16), generator=g, dtype=torch.float64)), 0.3, -1.1]
        whole = [sim.to_host(sim.get_advection_term(f, vel, s)) for s in ('ENO2', 'WENO5', 'WENO5Z')] \
            + [sim.to_host(sim.get_curvature_flow_term(f))]
        saved = pylset_base._SLAB_POINTS
        pylset_base._SLAB_POINTS = 300
        try:
            slabs = [sim.to_host(sim.get_advection_term(f, vel, s)) for s in ('ENO2', 'WENO5', 'WENO5Z')] \
                + [sim.to_host(sim.get_curvature_flow_term(f))]
        finally:
            pylset_base._SLAB_POINTS = saved
        for a, b in zip(whole, slabs):
            self.assertLess(np.max(np.abs(a - b)), EXACT_TOL)

    def test_zalesak_disc(self):
        # Slotted disc after one rigid revolution on a 100 x 100 grid (Zalesak 1979, Enright et al. 2002)
        miss = {}
        for scheme in ('WENO5', 'WENO5Z'):
            sim = make_sim([100.0, 100.0], [100, 100], bc_x='Mirror', bc_y='Mirror', interface_mobility=0.0,
                           update_scheme='RK3', band_width=None, advection_scheme=scheme)
            w = np.pi / 314.0
            sim.set_velocity_field(lambda x, y, t: [w * (50.0 - y), w * (x - 50.0)])
            x, y = sim.get_meshgrid()
            qx = np.abs(x - 50.0) - 2.5
            qy = np.abs(y - 67.5) - 17.5
            box = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
            phi0 = np.minimum(15.0 - np.hypot(x - 50.0, y - 75.0), box)
            sim.set_phi(phi0[None])
            steps = 1257
            sim.set_dtime(628.0 / steps)
            for _ in range(steps):
                sim.do_step_update()
            phi = sim.get_phi()[0]
            area0, area = np.sum(phi0 > 0), np.sum(phi > 0)
            miss[scheme] = np.sum((phi > 0) != (phi0 > 0)) / area0
            self.assertLess(abs(area - area0) / area0, 0.03)
            self.assertLess(miss[scheme], 0.06)
        self.assertLess(miss['WENO5Z'], miss['WENO5'])

    def test_velocity_function_matches_arrays(self):
        sim = make_sim([1.0, 1.0], [40, 36], interface_mobility=0.0, update_scheme='RK2')
        x, y = sim.get_meshgrid()
        u, v = 0.5 - y, x - 0.5
        phi0 = (0.2 - np.hypot(x - 0.5, y - 0.7))[None]
        sim.set_velocity_field([u, v])
        sim.set_phi(phi0)
        for _ in range(10):
            sim.do_step_update()
        a = sim.get_phi()
        sim2 = make_sim([1.0, 1.0], [40, 36], interface_mobility=0.0, update_scheme='RK2',
                        velocity_field=lambda x, y, t: [0.5 - y, x - 0.5])
        sim2.set_phi(phi0)
        for _ in range(10):
            sim2.do_step_update()
        self.assertLess(np.max(np.abs(sim2.get_phi() - a)), EXACT_TOL)
        self.assertAlmostEqual(sim.get_stable_dtime(), sim2.get_stable_dtime(), places=6)

    def test_stage_times(self):
        # A linear field moved by u = c t: the RK2 and RK3 stages integrate the velocity exactly
        # when the velocity is evaluated at the stage times (first order upwind is exact for linear fields)
        for scheme in ('RK2', 'RK3'):
            sim = make_sim([64.0, 8.0], [64, 8], bc_x='Mirror', interface_mobility=0.0, update_scheme=scheme,
                           advection_scheme='Upwind', band_width=None, velocity_field=lambda x, y, t: [0.5 * t, 0.0])
            x, _ = sim.get_meshgrid()
            sim.set_phi((x - 30.0)[None])
            sim.set_dtime(0.4)
            for _ in range(5):
                sim.do_step_update()
            t = sim.get_time()
            shift = 0.25 * t ** 2                        # integral of 0.5 t
            self.assertLess(np.max(np.abs(sim.get_phi()[0][28:36] - (x[28:36] - 30.0 - shift))), 1.0e3 * EXACT_TOL)

    def test_stable_dtime_and_options(self):
        sim = make_sim([2.0, 1.0], [40, 20], interface_mobility=0.0, cfl=0.5, velocity_field=[2.0, -0.5])
        self.assertAlmostEqual(sim.get_stable_dtime(), 0.5 / (2.0 / 0.05 + 0.5 / 0.05))
        sim.set_velocity_field(None)
        self.assertEqual(sim.get_stable_dtime(), float('inf'))
        with self.assertRaises(ValueError):
            sim.get_dtime()                                # nothing limits the time step
        sim.set_advection_scheme('eno2')
        self.assertEqual(sim.get_advection_scheme(), 'ENO2')
        with self.assertRaises(ValueError):
            sim.set_advection_scheme('WENO3')
        with self.assertRaises(ValueError):
            sim.set_velocity_field([1.0])                  # one component in 2D
        with self.assertRaises(ValueError):
            sim.set_velocity_field([np.zeros((3, 3)), 0.0])
        with self.assertRaises(ValueError):
            make_sim([1.0, 1.0], [8, 8], interface_mobility=-1.0)


class test_io(unittest.TestCase):

    def test_hdf5_roundtrip_and_vtk(self):
        sim = make_sim([32.0, 32.0], [32, 32], use_coloring=True)
        labels = sim.do_voronoi_labels(8, seed=5)
        sim.set_phi(sim.do_sdf(labels))
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, 'state')
            sim.save_hdf5(fn, fields={'labels': labels}, user_data={'note': 'test'})
            data = sim.load_hdf5(fn + '.h5')
            self.assertTrue(np.allclose(data['state']['phi'], sim.get_phi()))
            self.assertTrue(np.array_equal(data['domains']['domain_ids'], sim.get_domain_ids()))
            self.assertEqual(data['user']['note'], 'test')
            self.assertEqual(data['grid']['bc'], ['PERIODIC', 'PERIODIC'])
            sim.write_vtk_image(os.path.join(tmp, 'state'), [sim.get_phi_max(), sim.get_domain_map()],
                                ['phi_max', 'domain_id'])
            self.assertTrue(os.path.exists(os.path.join(tmp, 'state.vti')))
            sim.write_vtk_interfaces(os.path.join(tmp, 'interfaces'))
            self.assertTrue(os.path.exists(os.path.join(tmp, 'interfaces.vtp')))
            sim.write_vtk_collection(os.path.join(tmp, 'series'), ['state.vti'], [0.0])
            self.assertTrue(os.path.exists(os.path.join(tmp, 'series.pvd')))

    def test_hdf5_restart(self):
        # A run restored from a checkpoint written after the update cycle continues exactly, with coloring,
        # an energy function, orientations, stored energies and a scalar field with a source
        ori = np.random.default_rng(1).uniform(0.0, np.pi / 2, 16)

        def build():
            sim = make_sim([48.0, 48.0], [48, 48], use_coloring=True, bc_x='Mirror')
            sim.set_interface_energy(lambda a, b, n: 0.7 + 0.3 * np.abs(np.sin(2.0 * (ori[a - 1] - ori[b - 1]))))
            T = sim.add_scalar_field('T', value=1.0, conductivity=5.0)
            T.set_bc('x-', 'Robin', 1.0, coefficient=0.2)
            T.add_source(power=2.0, radius=6.0, center=[24.0, 24.0])
            return sim, T

        def start(sim):
            sim.set_phi(sim.do_sdf(sim.do_voronoi_labels(16, seed=4)))
            sim.set_domain_orientations(ori)
            sim.set_stored_energy({int(d): 0.05 * (d % 3) for d in sim.get_domain_ids()})

        def run(sim, n):
            for _ in range(n):
                sim.do_step_update()
                if sim.get_step() % 10 == 0:
                    sim.do_reinitialization()
                    sim.do_recoloring()
                    sim.do_property_update()
                    sim.do_field_update()

        simA, TA = build(); start(simA); run(simA, 40)
        simB, _ = build(); start(simB); run(simB, 20)
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, 'checkpoint')
            simB.save_hdf5(fn)
            simC, TC = build()
            data = simC.load_hdf5(fn, restore=True)
            self.assertEqual(data['meta']['schema_version'], '1.1.0')
            self.assertEqual(simC.get_step(), 20)
            run(simC, 20)
            self.assertEqual(simC.get_time(), simA.get_time())
            self.assertTrue(np.array_equal(simC.get_phi(), simA.get_phi()))
            self.assertTrue(np.array_equal(simC.get_domain_map(), simA.get_domain_map()))
            self.assertTrue(np.array_equal(TC.get_value(), TA.get_value()))
            # a scalar field missing in the simulation is created, and a different grid is refused
            sim = make_sim([48.0, 48.0], [48, 48], use_coloring=True, bc_x='Mirror')
            with contextlib.redirect_stdout(io.StringIO()):
                sim.load_hdf5(fn, restore=True)
            self.assertTrue(np.array_equal(sim.get_scalar_field('T').get_value(), simB.get_scalar_field('T').get_value()))
            self.assertEqual(sim.get_scalar_field('T').get_time(), simB.get_time())
            with self.assertRaises(ValueError):
                make_sim([48.0, 48.0], [48, 48], use_coloring=True).load_hdf5(fn, restore=True)
            import h5py
            with h5py.File(fn + '.h5', 'a') as fh:                       # as written by 0.0.1, without domain maps
                del fh['domains/domain_map_last'], fh['domains/domain_map0']
            with self.assertRaises(ValueError):
                make_sim([48.0, 48.0], [48, 48], use_coloring=True, bc_x='Mirror').load_hdf5(fn, restore=True)

    def test_vtk_interfaces_3d(self):
        import vtk
        sim = make_sim([24.0, 24.0, 24.0], [24, 24, 24], use_coloring=True)
        sim.set_phi(sim.do_sdf(sim.do_voronoi_labels(8, seed=2)))
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, 'interfaces.vtp')
            sim.write_vtk_interfaces(fn)
            reader = vtk.vtkXMLPolyDataReader()
            reader.SetFileName(fn)
            reader.Update()
            poly = reader.GetOutput()
            self.assertGreater(poly.GetNumberOfPolys(), 0)
            ids = set(int(poly.GetCellData().GetArray('domain_id').GetValue(i)) for i in range(poly.GetNumberOfCells()))
            self.assertTrue(ids.issubset(set(range(1, 9))))


@unittest.skipUnless(HAVE_GMSH, "gmsh is not installed")
class test_mesh(unittest.TestCase):

    @staticmethod
    def _measures(mesh):
        p = mesh['points'][mesh['cells']]
        e = p[:, 1:] - p[:, :1]
        if p.shape[2] == 2:
            return 0.5 * (e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0])
        return np.einsum('ij,ij->i', e[:, 0], np.cross(e[:, 1], e[:, 2])) / 6.0

    def test_mesh_domain_2d_disc(self):
        sim = make_sim([64.0, 64.0], [64, 64])
        x, y = sim.get_meshgrid()
        r = np.sqrt((x - 32.0) ** 2 + (y - 32.0) ** 2)
        sim.set_phi(np.stack([r - 15.0, 15.0 - r]))
        mesh = sim.mesh_domain()
        area = np.abs(self._measures(mesh))
        self.assertEqual(mesh['failed'], [])
        self.assertEqual(mesh['cells'].shape[1], 3)
        self.assertTrue(np.allclose(mesh['points'].min(axis=0), 0.0, atol=1e-9))
        self.assertTrue(np.allclose(mesh['points'].max(axis=0), 64.0, atol=1e-9))
        disc = area[mesh['domain_id'] == 2]
        self.assertAlmostEqual(disc.sum() / (np.pi * 15.0 ** 2), 1.0, delta=0.005)
        self.assertAlmostEqual(area[mesh['domain_id'] == 1].sum() / (64.0 ** 2 - np.pi * 15.0 ** 2), 1.0, delta=0.005)
        self.assertGreater(disc.max(), 4 * disc.min())            # graded, coarser inside
        only = sim.mesh_domain(2)
        self.assertEqual(set(np.unique(only['domain_id'])), {2})
        with self.assertRaises(ValueError):
            sim.mesh_domain([5])

    def test_mesh_domain_3d_colored(self):
        import vtk
        sim = make_sim([24.0, 24.0, 24.0], [24, 24, 24], use_coloring=True)
        labels = sim.do_voronoi_labels(8, seed=2)
        sim.set_phi(sim.do_sdf(labels))
        mesh = sim.mesh_domain(n_workers=2)
        vol = self._measures(mesh)
        self.assertEqual(mesh['failed'], [])
        self.assertTrue(np.all(vol > 0))
        self.assertEqual(set(np.unique(mesh['domain_id'])), set(range(1, 9)))
        per = np.bincount(mesh['domain_id'], weights=vol, minlength=9)[1:]
        ref = np.bincount(labels.ravel(), minlength=9)[1:]
        self.assertLess(np.max(np.abs(per - ref) / ref), 0.05)
        self.assertGreater(vol.sum() / 24.0 ** 3, 0.97)          # small gaps at junctions only
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, 'mesh')
            sim.write_vtk_mesh(fn, mesh)
            reader = vtk.vtkXMLUnstructuredGridReader()
            reader.SetFileName(fn + '.vtu')
            reader.Update()
            grid = reader.GetOutput()
            self.assertEqual(grid.GetNumberOfCells(), len(mesh['cells']))
            self.assertEqual(grid.GetCellType(0), vtk.VTK_TETRA)
            self.assertIsNotNone(grid.GetCellData().GetArray('domain_id'))


class test_scalar_field(unittest.TestCase):

    TOL = 1.0e-12 if TEST_DTYPE == torch.float64 else 1.0e-6

    def slab(self, n=32, **kwargs):
        # Quasi 1D slab along x, periodic along y
        sim = make_sim([1.0, 4.0 / n], [n, 4], bc_x='Mirror')
        return sim, sim.get_coordinates(0), sim.add_scalar_field('u', tolerance=self.TOL, **kwargs)

    def test_steady_face_conditions(self):
        # Linear profiles are exact for Dirichlet, Robin and Neumann faces and for two layers
        sim, x, f = self.slab(time_scheme='Steady', conductivity=2.0)
        f.set_bc('x-', 'Dirichlet', 1.0); f.set_bc('x+', 'Robin', 5.0, coefficient=3.0)
        f.do_update(1.0)
        np.testing.assert_allclose(f.get_value()[:, 0], 1.0 + 4.0 * 3.0 * x / (2.0 + 3.0), atol=1e3 * EXACT_TOL)
        sim, x, f = self.slab(time_scheme='Steady', conductivity=2.0)
        f.set_bc('x-', 'Neumann', 4.0); f.set_bc('x+', 'Dirichlet', 1.0)
        f.do_update(1.0)
        np.testing.assert_allclose(f.get_value()[:, 0], 1.0 + 2.0 * (1.0 - x), atol=1e3 * EXACT_TOL)
        sim, x, f = self.slab(time_scheme='Steady')
        f.set_conductivity(np.where(sim.get_meshgrid()[0] < 0.5, 1.0, 4.0))
        f.set_bc('x-', 'Dirichlet', 0.0); f.set_bc('x+', 'Dirichlet', 1.0)
        f.do_update(1.0)
        q = 1.0 / (0.5 + 0.5 / 4.0)                         # flux through both layers in series
        np.testing.assert_allclose(f.get_value()[:, 0], np.where(x < 0.5, q * x, 0.5 * q + q * (x - 0.5) / 4.0),
                                   atol=1e3 * EXACT_TOL)

    def test_radiation_faces(self):
        # Steady slab between u = 2 and radiation to 1: the linear profile is exact, with the face value Tb
        # from (2 - Tb) = 0.5 (Tb^4 - 1). Lumped radiative cooling du/dt = -2 u^4 gives (1 + 6 t)^(-1/3)
        sim, x, f = self.slab(time_scheme='Steady')
        f.set_bc('x-', 'Dirichlet', 2.0); f.set_bc('x+', 'Radiation', 1.0, coefficient=0.5)
        f.do_update(1.0)
        Tb = brentq(lambda T: (2.0 - T) - 0.5 * (T ** 4 - 1.0), 1.0, 2.0)
        np.testing.assert_allclose(f.get_value()[:, 0], 2.0 - (2.0 - Tb) * x, atol=1e3 * EXACT_TOL)
        self.assertLess(f.get_solver_info()['newton_iterations'], 12)

        def cooling(scheme, nt, n=256, k=1.0e5):
            sim, x, f = self.slab(n, time_scheme=scheme, conductivity=k, value=1.0)
            for face in ('x-', 'x+'):
                f.set_bc(face, 'Radiation', 0.0, coefficient=1.0)
            for _ in range(nt):
                f.do_update(0.2 / nt)
            return f.get_value().mean() - 2.2 ** (-1.0 / 3.0)
        e20, e40 = cooling('Implicit', 20), cooling('Implicit', 40)
        self.assertAlmostEqual(e20 / e40, 2.0, delta=0.1)               # first order in time
        self.assertLess(abs(cooling('Crank-Nicolson', 20)), 0.03 * abs(e20))
        self.assertLess(abs(cooling('Explicit', 1, 16, 10.0) - cooling('Crank-Nicolson', 200, 16, 10.0)), 1e-4)
        with self.assertRaises(ValueError):
            f.set_bc('x-', 'Radiation', 1.0)                            # needs a coefficient

    def test_steady_source_order(self):
        # u'' = -2 with u = 0 at both faces gives x (1 - x), with second order errors
        err = []
        for n in (16, 32):
            sim, x, f = self.slab(n, time_scheme='Steady', source=2.0)
            f.set_bc('x-', 'Dirichlet', 0.0); f.set_bc('x+', 'Dirichlet', 0.0)
            f.do_update(1.0)
            err.append(np.abs(f.get_value()[:, 0] - x * (1.0 - x)).max())
        self.assertAlmostEqual(err[0] / err[1], 4.0, delta=0.2)

    def test_transient_decay(self):
        # A sine mode between two Dirichlet faces decays as exp(-pi^2 t)
        def error(scheme, nt):
            sim, x, f = self.slab(128, time_scheme=scheme, value=lambda X, Y: torch.sin(np.pi * X) + 0.0 * Y)
            f.set_bc('x-', 'Dirichlet', 0.0); f.set_bc('x+', 'Dirichlet', 0.0)
            for _ in range(nt):
                f.do_update(0.05 / nt)
            return np.abs(f.get_value()[:, 0] - np.sin(np.pi * x) * np.exp(-np.pi ** 2 * 0.05)).max()
        e10, e20 = error('Implicit', 10), error('Implicit', 20)
        self.assertAlmostEqual(e10 / e20, 2.0, delta=0.1)   # first order in time
        self.assertLess(error('Crank-Nicolson', 10), 0.02 * e10)
        self.assertLess(error('Explicit', 1), 1.0e-4)

    def test_gaussian_pulse_3d(self):
        # A Gaussian in a periodic box keeps its integral and its variance grows by 2 k t / c per axis
        sim = make_sim([32.0] * 3, [32] * 3)
        g = lambda X, Y, Z: torch.exp(-((X - 16) ** 2 + (Y - 16) ** 2 + (Z - 16) ** 2) / (2 * 4.0))
        f = sim.add_scalar_field('u', value=g, capacity=2.0, conductivity=3.0, time_scheme='Crank-Nicolson',
                                 tolerance=self.TOL)
        m0 = f.get_value().sum()
        for _ in range(8):
            f.do_update(0.5)
        u = f.get_value()
        self.assertAlmostEqual(u.sum() / m0, 1.0, delta=1e2 * EXACT_TOL)
        x = sim.get_coordinates(0)
        var = (u.sum(axis=(1, 2)) * (x - 16.0) ** 2).sum() / u.sum()
        self.assertAlmostEqual(var / (4.0 + 2.0 * 3.0 / 2.0 * 4.0), 1.0, delta=0.01)

    def test_time_dependent_values(self):
        # Face values and sources given as functions of time are evaluated at the end of an implicit step
        sim, x, f = self.slab(time_scheme='Steady', source=lambda X, Y, t: 0.0 * X + 2.0 * t)
        f.set_bc('x-', 'Dirichlet', lambda t: 4.0 * t); f.set_bc('x+', 'Dirichlet', 0.0)
        f.do_update(0.5)
        np.testing.assert_allclose(f.get_value()[:, 0], 2.0 * (1.0 - x) + x * (1.0 - x) / 2.0, atol=2e-3)

    def test_multigrid_preconditioner(self):
        # The V-cycle gives the same solution as the diagonal preconditioner in far fewer iterations,
        # with conductivity jumps of a factor 100, on grids that can only be halved along some axes
        for ndiv, size in (([96, 80], [96.0, 80.0]), ([45, 30], [45.0, 30.0]), ([32, 24, 16], [32.0, 24.0, 16.0])):
            sim = make_sim(size, ndiv, bc_x='Mirror')
            lab = sim.do_voronoi_labels(12, seed=5)
            k = 10.0 ** np.random.default_rng(2).uniform(-1.0, 1.0, lab.max() + 1)[lab]
            out = {}
            for pc in ('Multigrid', 'Jacobi'):
                f = sim.add_scalar_field(pc, value=lambda *X: torch.exp(-((X[0] - 10.0) ** 2 + (X[1] - 10.0) ** 2) / 20.0),
                                         conductivity=k, source=0.1, preconditioner=pc, tolerance=self.TOL)
                f.set_bc('x-', 'Dirichlet', 0.0); f.set_bc('x+', 'Robin', 1.0, coefficient=0.5)
                f.do_update(50.0)
                out[pc] = (f.get_value(), f.get_solver_info()['iterations'])
            np.testing.assert_allclose(out['Multigrid'][0], out['Jacobi'][0], atol=1e4 * EXACT_TOL)
            if ndiv[0] != 45:                                   # a grid that cannot be halved along x coarsens less
                self.assertLess(out['Multigrid'][1], 30)
            self.assertLess(out['Multigrid'][1], out['Jacobi'][1] / 4)

    def test_localized_sources(self):
        # The deposited energy equals the integral of the power for sources at rest and moving, with a power
        # that changes in time and an active interval, for every time scheme and on mirror and periodic axes
        for bc_x in ('Periodic', 'Mirror'):
            for scheme in ('Implicit', 'Crank-Nicolson', 'Explicit'):
                sim = make_sim([64.0, 48.0], [64, 48], bc_x=bc_x)
                f = sim.add_scalar_field('T', capacity=2.0, conductivity=1.5, time_scheme=scheme, tolerance=self.TOL)
                f.add_source(3.0, 3.0, center=[20.0, 24.0])
                f.add_source(lambda t: 1.0 + t, 4.0, path=[[0.0, 10.0, 10.0], [5.0, 50.0, 30.0]], profile='Uniform',
                             time=(1.2, 3.7))
                for _ in range(10):
                    f.do_update(0.5)
                exact = 15.0 + (3.7 + 3.7 ** 2 / 2.0) - (1.2 + 1.2 ** 2 / 2.0)
                self.assertAlmostEqual(2.0 * f.get_value().sum() / exact, 1.0, delta=1e3 * EXACT_TOL)
        # A source crossing 32 cells in one step leaves a uniform track
        sim = make_sim([64.0, 48.0], [64, 48])
        f = sim.add_scalar_field('T', conductivity=0.0)
        f.add_source(1.0, 2.0, path=[[0.0, 16.0, 24.0], [1.0, 48.0, 24.0]])
        f.do_update(1.0)
        u, x = f.get_value(), sim.get_coordinates(0)
        self.assertAlmostEqual(u[(x > 20.0) & (x < 44.0)].sum() / u.sum(), 0.75, delta=1e-3)
        self.assertEqual(f.get_sources(), ['source_0'])
        f.remove_source('source_0')
        self.assertEqual(f.get_sources(), [])

    def test_gaussian_source_kernel_3d(self):
        # A continuous Gaussian source with sigma = radius/2 raises the center value to
        # P / (c (2 pi)^(3/2) D) (1/sigma - (sigma^2 + 2 D t)^(-1/2))
        sim = make_sim([48.0] * 3, [48] * 3)
        f = sim.add_scalar_field('T', time_scheme='Crank-Nicolson', tolerance=self.TOL)
        f.add_source(100.0, 8.0, center=[24.5] * 3)
        for _ in range(20):
            f.do_update(0.5)
        exact = 100.0 / (2.0 * np.pi) ** 1.5 * (1.0 / 4.0 - 1.0 / np.sqrt(16.0 + 20.0))
        self.assertAlmostEqual(f.get_value()[24, 24, 24] / exact, 1.0, delta=0.01)

    def test_source_of_field(self):
        # A source f(x, y, t, u) = -u, taken at the start of each step, gives (1 - dt)^n
        sim = make_sim([16.0, 16.0], [16, 16])
        f = sim.add_scalar_field('T', value=1.0, source=lambda x, y, t, u: -u, tolerance=self.TOL)
        for _ in range(100):
            f.do_update(0.01)
        self.assertAlmostEqual(float(f.get_value().mean()), 0.99 ** 100, delta=1e2 * EXACT_TOL)

    def test_follows_simulation_time(self):
        # do_field_update() brings the field to the time of the level sets, and periodic faces stay periodic
        sim = make_sim([32.0, 32.0], [32, 32])
        x, y = sim.get_meshgrid()
        sim.set_phi(sim.do_sdf(np.where((x - 16) ** 2 + (y - 16) ** 2 < 100, 1, 2)))
        f = sim.add_scalar_field('T', value=1.0, source=0.5)
        with self.assertRaises(ValueError):
            f.set_bc('x-', 'Dirichlet', 0.0)
        for i in range(6):
            sim.do_step_update()
            if i % 3 == 2:
                sim.do_field_update()
        self.assertAlmostEqual(f.get_time(), sim.get_time(), delta=1e-12)
        np.testing.assert_allclose(f.get_value(), 1.0 + 0.5 * sim.get_time(), atol=1e3 * EXACT_TOL)
        self.assertIs(sim.get_scalar_field('T'), f)


class test_field_properties(unittest.TestCase):

    @staticmethod
    def circle():
        sim = make_sim([64.0, 64.0], [64, 64])
        x, y = sim.get_meshgrid()
        sim.set_phi(sim.do_sdf(np.where((x - 32) ** 2 + (y - 32) ** 2 < 20 ** 2, 1, 2)))
        return sim

    @staticmethod
    def advance(sim, t_end, field_update=True, record=None):
        out = []
        while sim.get_time() < t_end:
            sim.do_step_update()
            if field_update:
                sim.do_field_update()
            if sim.get_step() % 20 == 0:
                sim.do_reinitialization()
                sim.do_interaction_correction()
                sim.do_reinitialization()
                sim.do_property_update()
                out.append((sim.get_time(), record(sim)))
        return np.array(out)

    def test_mobility_factor_in_time(self):
        # A field rising as 1 + 0.02 t and the mobility factor u give R^2 = R0^2 - 2 (t + 0.01 t^2)
        sim = self.circle()
        sim.add_scalar_field('T', value=1.0, source=0.02)
        sim.set_field_dependence('T', mobility=lambda u: u)
        dt0 = sim.get_dtime()
        t, r2 = self.advance(sim, 60.0, record=lambda s: s.get_smooth_area(s.get_phi()[0]) / np.pi).T
        p = np.polyfit(t, r2, 2)
        self.assertAlmostEqual(p[0] / -0.02, 1.0, delta=0.03)
        self.assertAlmostEqual(p[1] / -2.0, 1.0, delta=0.01)
        self.assertAlmostEqual(sim.get_dtime() * (1.0 + 0.02 * sim.get_time()) / dt0, 1.0, delta=1e3 * EXACT_TOL)

    def test_energy_from_field(self):
        # An energy factor and an energy function reading the field both scale the shrinkage rate
        for kind in ('factor', 'function'):
            sim = self.circle()
            sim.add_scalar_field('T', value=3.0)
            if kind == 'factor':
                sim.set_field_dependence('T', energy=lambda u: 0.5 * u)
            else:
                sim.set_interface_energy(lambda a, b, n, u: 0.5 * u, field='T')
            t, r2 = self.advance(sim, 100.0, False, lambda s: s.get_smooth_area(s.get_phi()[0]) / np.pi).T
            self.assertAlmostEqual(np.polyfit(t, r2, 1)[0] / -3.0, 1.0, delta=0.01)

    def test_mobility_in_gradient(self):
        # A flat boundary driven by stored energy in the steady field u = 1 + x/32 with the mobility
        # factor u moves as dx/dt = dE (1 + x/32), so x + 32 grows as exp(dE t / 32)
        sim = make_sim([64.0, 8.0], [64, 8], bc_x='Mirror', correction_method='Source')
        x, _ = sim.get_meshgrid()
        sim.set_phi(sim.do_sdf(np.where(x < 16.0, 1, 2)))
        sim.set_stored_energy({1: 0.0, 2: 0.05})
        T = sim.add_scalar_field('T', time_scheme='Steady')
        T.set_bc('x-', 'Dirichlet', 1.0)
        T.set_bc('x+', 'Dirichlet', 3.0)
        sim.do_field_update()                               # the steady field is solved at t = 0
        sim.set_field_dependence('T', mobility=lambda u: u)
        t, pos = self.advance(sim, 120.0, False, lambda s: s.get_smooth_area(s.get_phi()[0]) / 8.0).T
        rate = np.polyfit(t, np.log(pos + 32.0), 1)[0]
        self.assertAlmostEqual(rate / (0.05 / 32.0), 1.0, delta=0.02)


class test_field_domains(unittest.TestCase):

    TOL = 1.0e-12 if TEST_DTYPE == torch.float64 else 1.0e-6

    def disc(self, n, R, center=(0.5, 0.5), outer=None, **kwargs):
        # Exact signed distances of a disc (domain 1), an annulus (2) and the outside (3) if outer is given
        sim = make_sim([1.0, 1.0], [n, n], **kwargs)
        x, y = sim.get_meshgrid()
        r = np.hypot(x - center[0], y - center[1])
        if outer is None:
            sim.set_phi(np.stack([R - r, r - R]))
        else:
            sim.set_phi(np.stack([R - r, np.minimum(r - R, outer - r), r - outer]))
            sim.set_domain_mobile(3, False)
        sim.set_domain_mobile(1, False)
        return sim, r

    def test_dirichlet_and_robin_surfaces(self):
        # Steady field in an annulus between a disc held at 1 and an outer region held at 2 or exchanging
        # with 2 through a transfer coefficient, u = 1 + B ln(r/R1), second order for Dirichlet surfaces
        R1, R2, c = 0.15, 0.4, (0.513, 0.493)
        err = {}
        for outer, n in (('Dirichlet', 64), ('Dirichlet', 128), ('Robin', 128)):
            sim, r = self.disc(n, R1, c, R2, bc_x='Mirror', bc_y='Mirror')
            f = sim.add_scalar_field('u', time_scheme='Steady', tolerance=self.TOL)
            f.set_domain_condition(1, 'Dirichlet', 1.0)
            if outer == 'Dirichlet':
                f.set_domain_condition(3, 'Dirichlet', 2.0)
                B = 1.0 / np.log(R2 / R1)
            else:
                f.set_domain_condition(3, 'Robin', 2.0, coefficient=3.0)
                B = 3.0 / (1.0 / R2 + 3.0 * np.log(R2 / R1))
            sim.do_field_update()
            m = (r > R1) & (r < R2)
            err[(outer, n)] = np.abs(f.get_value()[m] - 1.0 - B * np.log(r[m] / R1)).max()
            self.assertLess(f.get_solver_info()['iterations'], 30)
            self.assertTrue(np.all(f.get_value()[r < R1] == 1.0))        # removed Dirichlet domain shows its value
        self.assertGreater(err[('Dirichlet', 64)] / err[('Dirichlet', 128)], 3.0)
        self.assertLess(err[('Dirichlet', 128)], 5e-4)
        self.assertLess(err[('Robin', 128)], 3e-3)

    def test_removed_cells_filled(self):
        # Cells of a removed 'Neumann' disc take the value of the nearest remaining cell, so that an
        # Arrhenius mobility of a 'Steady' field, started from zero, stays finite there
        sim, r = self.disc(64, 0.2, bc_x='Mirror')
        f = sim.add_scalar_field('T', time_scheme='Steady', tolerance=self.TOL)
        f.set_bc('x-', 'Dirichlet', 0.8)
        f.set_bc('x+', 'Dirichlet', 1.0)
        f.set_domain_condition(1, 'Neumann', 0.0)
        sim.do_field_update()
        u = f.get_value()
        inside = r < 0.2 - 1.0 / 64
        self.assertGreater(u[inside].min(), 0.8)
        self.assertLess(u[inside].max(), 1.0)
        # Each removed cell holds the value of a remaining cell within one grid spacing of the surface
        rim = u[(r >= 0.2) & (r < 0.2 + 1.5 / 64)]
        self.assertGreaterEqual(u[inside].min(), rim.min() - 1e-12)
        self.assertLessEqual(u[inside].max(), rim.max() + 1e-12)
        sim.set_field_dependence('T', mobility=lambda T: torch.exp(-10.0 * (1.0 / T - 1.0)))
        self.assertTrue(np.isfinite(sim.get_dtime()) and sim.get_dtime() > 0.0)

    def test_neumann_surface_flux(self):
        # A disc surface giving the flux 2 into a periodic box adds the energy 2 (2 pi R) t
        R = 0.15
        sim, r = self.disc(128, R, (0.51, 0.47))
        f = sim.add_scalar_field('u', tolerance=self.TOL)
        f.set_domain_condition(1, 'Neumann', 2.0)
        for _ in range(10):
            f.do_update(0.005)
        energy = f.get_value()[r > R].sum() / 128 ** 2
        self.assertAlmostEqual(energy / (2.0 * 2.0 * np.pi * R * 0.05), 1.0, delta=0.015)
        with self.assertRaises(ValueError):
            f.set_domain_condition(2, 'Dirichlet', 0.0)                 # domain 2 is mobile

    def test_radiation_surface(self):
        # A uniform source 1 in a periodic box, removed by a disc radiating to 1: with a high conductivity the
        # field is nearly uniform at Ts, with 2 pi R (Ts^4 - 1) = 1 - pi R^2
        R = 0.15
        err = []
        for n in (64, 128):
            sim, r = self.disc(n, R, (0.51, 0.47))
            f = sim.add_scalar_field('u', time_scheme='Steady', tolerance=self.TOL, conductivity=1.0e3,
                                     source=1.0, value=1.0)
            f.set_domain_condition(1, 'Radiation', 1.0, coefficient=1.0)
            sim.do_field_update()
            Ts = (1.0 + (1.0 - np.pi * R ** 2) / (2.0 * np.pi * R)) ** 0.25
            err.append(abs(f.get_value()[r > R].mean() / Ts - 1.0))
            self.assertLess(f.get_solver_info()['newton_iterations'], 10)
        self.assertLess(err[1], 2e-3)
        self.assertLess(err[1], err[0])
        self.assertEqual(f.get_domain_conditions(), {1: 'Radiation'})

    def test_material_domain(self):
        # A circular inclusion with four times the conductivity in a uniform gradient carries the gradient
        # 2/(1 + 4) inside, and a source and capacity of the inclusion keep the energy balance
        R = 0.08
        sim, r = self.disc(128, R, bc_x='Mirror')
        f = sim.add_scalar_field('u', time_scheme='Steady', tolerance=self.TOL)
        f.set_bc('x-', 'Dirichlet', 0.0)
        f.set_bc('x+', 'Dirichlet', 1.0)
        f.set_domain_condition(1, 'Material', conductivity=4.0)
        sim.do_field_update()
        g = np.gradient(f.get_value(), sim.get_coordinates(0), axis=0)[r < 0.6 * R].mean()
        self.assertAlmostEqual(g / 0.4, 1.0, delta=0.04)
        R = 0.2
        sim, r = self.disc(128, R)
        f = sim.add_scalar_field('u', tolerance=self.TOL)
        f.set_domain_condition(1, 'Material', capacity=3.0, source=5.0)
        for _ in range(10):
            f.do_update(0.01)
        energy = (np.where(r < R, 3.0, 1.0) * f.get_value()).sum() / 128 ** 2
        self.assertAlmostEqual(energy / (5.0 * np.pi * R ** 2 * 0.1), 1.0, delta=0.02)
        self.assertEqual(f.get_domain_conditions(), {1: 'Material'})

def icosphere(level):
    """Vertices on the unit sphere and triangles of a subdivided icosahedron."""
    t = (1.0 + 5.0 ** 0.5) / 2.0
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=float)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    V /= np.linalg.norm(V, axis=1)[:, None]
    for _ in range(level):
        edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        uniq, inv = np.unique(edges, axis=0, return_inverse=True)
        mid = V[uniq[:, 0]] + V[uniq[:, 1]]
        mid /= np.linalg.norm(mid, axis=1)[:, None]
        m = inv.reshape(-1)[:, None].reshape(3, -1).T + V.shape[0]      # midpoints of edges 01, 12, 20
        V = np.concatenate([V, mid])
        a, b, c = F.T
        F = np.concatenate([np.stack([a, m[:, 0], m[:, 2]], 1), np.stack([b, m[:, 1], m[:, 0]], 1),
                            np.stack([c, m[:, 2], m[:, 1]], 1), m])
    return V, F


def box_sdf(x, center, half):
    """Signed distance to an axis aligned box, positive inside."""
    q = np.stack([np.abs(x[a] - center[a]) - half for a in range(len(x))])
    return -(np.linalg.norm(np.maximum(q, 0.0), axis=0) + np.minimum(q.max(axis=0), 0.0))


CUBE_CELLS = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                       [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


class test_surface(unittest.TestCase):

    def test_sphere(self):
        # Sphere across the periodic boundaries, as 5120 triangles in both orientations
        sim = make_sim([32.0] * 3, [32] * 3)
        V, F = icosphere(4)
        R, c = 9.0, np.array([2.0, 16.0, 30.0])
        phi = sim.do_surface_sdf(V * R + c, F)
        x = sim.get_meshgrid()
        r2 = 0.0
        for a in range(3):
            d = x[a] - c[a]
            d -= 32.0 * np.round(d / 32.0)
            r2 = r2 + d * d
        exact = np.clip(R - np.sqrt(r2), -6.0, 6.0)
        self.assertLess(np.abs(phi - exact).max(), 0.02)               # the triangles lie within 0.02 of the sphere
        self.assertTrue(np.all(np.sign(phi[np.abs(exact) > 0.05]) == np.sign(exact[np.abs(exact) > 0.05])))
        F[::2] = F[::2, ::-1]
        self.assertLess(np.abs(sim.do_surface_sdf(V * R + c, F) - phi).max(), 1e-12)

    def test_cube_and_square(self):
        # Edges and vertices on grid lines, so that lines pass exactly through them
        sim = make_sim([24.0] * 3, [24] * 3, bc_x='Mirror', bc_y='Mirror', bc_z='Mirror')
        V = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float) * 12.0 + 6.5
        phi = sim.do_surface_sdf(V, CUBE_CELLS, band_width=4.0)
        exact = np.clip(box_sdf(sim.get_meshgrid(), [12.5] * 3, 6.0), -4.0, 4.0)
        self.assertLess(np.abs(phi - exact).max(), 1e-12)
        sim = make_sim([32.0, 32.0], [32, 32])
        V = np.array([[8.5, 8.5], [24.5, 8.5], [24.5, 24.5], [8.5, 24.5]])
        phi = sim.do_surface_sdf(V, np.array([[0, 1], [1, 2], [2, 3], [3, 0]]))
        exact = np.clip(box_sdf(sim.get_meshgrid(), [16.5] * 2, 8.0), -6.0, 6.0)
        self.assertLess(np.abs(phi - exact).max(), 1e-12)

    def test_disc_periodic(self):
        sim = make_sim([64.0, 48.0], [64, 48])
        n, R, c = 300, 14.0, np.array([60.0, 3.0])
        th = 2.0 * np.pi * np.arange(n) / n
        V = np.stack([R * np.cos(th), R * np.sin(th)], axis=1) + c
        phi = sim.do_surface_sdf(V, np.stack([np.arange(n), (np.arange(n) + 1) % n], axis=1))
        x = sim.get_meshgrid()
        r2 = 0.0
        for a, L in enumerate((64.0, 48.0)):
            d = x[a] - c[a]
            d -= L * np.round(d / L)
            r2 = r2 + d * d
        exact = np.clip(R - np.sqrt(r2), -6.0, 6.0)
        self.assertLess(np.abs(phi - exact).max(), R * (1.0 - np.cos(np.pi / n)) + 1e-12)

    def test_open_surface(self):
        sim = make_sim([32.0] * 3, [32] * 3)
        V, F = icosphere(2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            phi = sim.do_surface_sdf(V * 10.0 + 16.0, F[3:])
        self.assertIn('does not seem to be closed', out.getvalue())
        self.assertGreater(phi[16, 16, 16], 0.0)
        with self.assertRaises(ValueError):
            sim.do_surface_sdf(V, F[:, :2])
        sim.set_band_width(None)
        with self.assertRaises(ValueError):
            sim.do_surface_sdf(V * 10.0 + 16.0, F)

    def test_repeated_cells(self):
        # Repeated triangles, also with repeated vertices, would cancel in the crossing count
        sim = make_sim([32.0] * 3, [32] * 3)
        V, F = icosphere(2)
        V = V * 10.0 + 16.0
        ref = sim.do_surface_sdf(V, F)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            phi = sim.do_surface_sdf(np.vstack([V, V]), np.vstack([F, F[:, ::-1] + len(V)]))
        self.assertIn(f'{len(F)} repeated surface cells were removed', out.getvalue())
        self.assertNotIn('does not seem to be closed', out.getvalue())
        np.testing.assert_allclose(phi, ref, atol=1e-12)

    def test_exact_sdf_in_do_sdf(self):
        # Polycrystal around an immobile disc with the exact distance to its surface
        sim = make_sim([64.0, 64.0], [64, 64], use_coloring=True)
        n, R = 200, 12.3
        th = 2.0 * np.pi * np.arange(n) / n
        V = np.stack([R * np.cos(th), R * np.sin(th)], axis=1) + 32.0
        sdf = sim.do_surface_sdf(V, np.stack([np.arange(n), (np.arange(n) + 1) % n], axis=1))
        grains = sim.do_voronoi_labels(12, seed=2)
        labels = np.where(sdf > 0, 99, grains)
        phi = sim.do_sdf(labels, immobile_ids=[99], exact_sdf={99: sdf})
        k = int(sim.get_domain_field()[sim.get_domain_ids() == 99][0])
        self.assertLess(np.abs(phi[k] - sdf).max(), 1e-12)
        # The mobile domains are unchanged
        ref = sim.do_sdf(labels, immobile_ids=[99])
        others = [j for j in range(phi.shape[0]) if j != k]
        self.assertLess(np.abs(phi[others] - ref[others]).max(), 1e-12)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sim.do_sdf(np.where(sdf > 3.0, 99, grains), immobile_ids=[99], exact_sdf={99: sdf})
        self.assertIn('differ from the sign', out.getvalue())
        with self.assertRaises(ValueError):
            sim.do_sdf(labels, exact_sdf={1234: sdf})
        with self.assertRaises(ValueError):
            sim.do_sdf(labels, exact_sdf={99: sdf[:10]})

    def test_load_stl_vtp(self):
        sim = make_sim([24.0] * 3, [24] * 3, bc_x='Mirror', bc_y='Mirror', bc_z='Mirror')
        V = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float)
        tri = V[CUBE_CELLS]
        with tempfile.TemporaryDirectory() as tmp:
            # Binary and ASCII STL of a unit cube, scaled and moved into the domain
            rec = np.zeros(12, dtype=np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')]))
            rec['v'] = tri
            with open(os.path.join(tmp, 'cube_b.stl'), 'wb') as f:
                f.write(b'\0' * 80 + np.uint32(12).tobytes() + rec.tobytes())
            with open(os.path.join(tmp, 'cube_a.stl'), 'w') as f:
                f.write('solid cube\n')
                for t in tri:
                    f.write(' facet normal 0 0 0\n  outer loop\n')
                    for v in t:
                        f.write(f'   vertex {v[0]} {v[1]} {v[2]}\n')
                    f.write('  endloop\n endfacet\n')
                f.write('endsolid cube\n')
            exact = np.clip(box_sdf(sim.get_meshgrid(), [12.5] * 3, 6.0), -6.0, 6.0)
            for name in ('cube_b.stl', 'cube_a.stl'):
                Vs, Cs = sim.load_surface(os.path.join(tmp, name), scale=12.0, offset=[6.5] * 3)
                self.assertEqual(Vs.shape, (8, 3))
                self.assertEqual(Cs.shape, (12, 3))
                self.assertLess(np.abs(sim.do_surface_sdf(Vs, Cs) - exact).max(), 1e-12)
            # VTK polygon data with quadrilateral faces
            import vtk
            quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
            pts, polys = vtk.vtkPoints(), vtk.vtkCellArray()
            for v in V:
                pts.InsertNextPoint(*v)
            for q in quads:
                polys.InsertNextCell(4, q)
            pd = vtk.vtkPolyData()
            pd.SetPoints(pts)
            pd.SetPolys(polys)
            w = vtk.vtkXMLPolyDataWriter()
            w.SetFileName(os.path.join(tmp, 'cube.vtp'))
            w.SetInputData(pd)
            w.Write()
            Vs, Cs = sim.load_surface(os.path.join(tmp, 'cube.vtp'), scale=12.0, offset=[6.5] * 3)
            self.assertEqual(Cs.shape, (12, 3))
            self.assertLess(np.abs(sim.do_surface_sdf(Vs, Cs) - exact).max(), 1e-12)
            sim2 = make_sim([16.0, 16.0], [16, 16])
            with self.assertRaises(ValueError):
                sim2.load_surface(os.path.join(tmp, 'cube_b.stl'))
            open(os.path.join(tmp, 'cube.xyz'), 'w').close()
            with self.assertRaises(ValueError):
                sim.load_surface(os.path.join(tmp, 'cube.xyz'))

    @unittest.skipUnless(HAVE_GMSH, 'gmsh not installed')
    def test_load_gmsh(self):
        import gmsh
        with tempfile.TemporaryDirectory() as tmp:
            # 2D: a circle in a .geo file, meshed with the grid spacing
            geo = os.path.join(tmp, 'circle.geo')
            with open(geo, 'w') as f:
                f.write('SetFactory("OpenCASCADE");\nCircle(1) = {0, 0, 0, 10};\nPhysical Curve("wall") = {1};\n')
            sim = make_sim([48.0, 48.0], [48, 48])
            V, C = sim.load_surface(geo, offset=[24.0, 24.0])
            self.assertEqual(C.shape[1], 2)
            x = sim.get_meshgrid()
            exact = np.clip(10.0 - np.hypot(x[0] - 24.0, x[1] - 24.0), -6.0, 6.0)
            self.assertLess(np.abs(sim.do_surface_sdf(V, C) - exact).max(), 0.02)
            # 3D: a sphere and a box as two physical groups of a .msh file, in millimeters
            gmsh.initialize(readConfigFiles=False)
            gmsh.option.setNumber('General.Terminal', 0)
            gmsh.model.add('two')
            gmsh.model.occ.addSphere(0.0, 0.0, 0.0, 0.6, 1)
            gmsh.model.occ.addBox(1.0, -0.5, -0.5, 1.0, 1.0, 1.0, 2)
            gmsh.model.occ.synchronize()
            gmsh.model.addPhysicalGroup(2, [s for d, s in gmsh.model.getBoundary([(3, 1)])], 5, name='ball')
            gmsh.model.addPhysicalGroup(2, [s for d, s in gmsh.model.getBoundary([(3, 2)])], 6, name='block')
            gmsh.option.setNumber('Mesh.MeshSizeMax', 0.05)
            gmsh.model.mesh.generate(2)
            msh = os.path.join(tmp, 'two.msh')
            gmsh.write(msh)
            gmsh.finalize()
            sim = make_sim([40.0, 24.0, 24.0], [40, 24, 24], bc_x='Mirror')
            V, C = sim.load_surface(msh, scale=10.0, offset=[10.0, 12.0, 12.0], group='ball')
            x = sim.get_meshgrid()
            r = np.sqrt((x[0] - 10.0) ** 2 + (x[1] - 12.0) ** 2 + (x[2] - 12.0) ** 2)
            self.assertLess(np.abs(sim.do_surface_sdf(V, C) - np.clip(6.0 - r, -6.0, 6.0)).max(), 0.03)
            V, C = sim.load_surface(msh, scale=10.0, offset=[10.0, 12.0, 12.0], group=6)
            exact = np.clip(box_sdf(x, [25.0, 12.0, 12.0], 5.0), -6.0, 6.0)
            self.assertLess(np.abs(sim.do_surface_sdf(V, C) - exact).max(), 1e-9)
            with self.assertRaises(ValueError):
                sim.load_surface(msh, group='missing')


if __name__ == '__main__':
    unittest.main()
