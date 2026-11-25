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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import pylset

try:
    import skfmm  # noqa: F401
    HAVE_SKFMM = True
except ImportError:
    HAVE_SKFMM = False


TEST_DEVICE = os.environ.get('PYLSET_TEST_DEVICE', 'cpu').lower()
TEST_DTYPE = torch.float32 if os.environ.get('PYLSET_TEST_DTYPE', 'float64') == 'float32' else torch.float64
EXACT_TOL = 1.0e-5 if TEST_DTYPE == torch.float32 else 1.0e-9


def make_sim(domain_size, ndiv, **kwargs):
    cfg = dict(device_type='cpu', torch_threads=4, torch_threads_interop=4, dtype_gpu=TEST_DTYPE)
    if TEST_DEVICE.startswith('gpu'):
        cfg['device_type'] = 'gpu'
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

    def test_shrinking_circle(self):
        # Area of a shrinking circle decreases at the rate 2 pi mu gamma.
        # Reinitialization every 20 steps, see the notes in do_reinitialization().
        sim = make_sim([64.0, 64.0], [64, 64], interface_mobility=1.0, interface_energy=1.0, curvature_form='full')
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
        sim = make_sim([40.0, 40.0, 40.0], [40, 40, 40], curvature_form='full')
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

    def test_misorientation_and_property_functions(self):
        sim = make_sim([8.0, 8.0, 8.0], [8, 8, 8])
        def rz(t):
            return np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
        theta = sim.get_misorientation_angle(np.array([rz(0.1)]), np.array([rz(0.1 + np.radians(80.0))]))
        self.assertAlmostEqual(float(np.degrees(theta[0])), 10.0, places=6)    # 80 degrees about <001> is 10 with cubic symmetry
        theta2 = sim.get_misorientation_angle(np.array([0.1]), np.array([0.1 + np.radians(80.0)]), symmetry=4)
        self.assertAlmostEqual(float(np.degrees(theta2[0])), 10.0, places=6)
        g = sim.get_read_shockley_energy(np.radians([5.0, 15.0, 40.0]))
        self.assertAlmostEqual(float(g[1]), 1.0)
        self.assertAlmostEqual(float(g[2]), 1.0)
        self.assertLess(float(g[0]), 1.0)
        m = sim.get_sigmoidal_mobility(np.radians([1.0, 40.0]))
        self.assertLess(float(m[0]), 0.01)
        self.assertGreater(float(m[1]), 0.999)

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
        sim = make_sim([96.0, 96.0], [96, 96], interface_energy=energy, anisotropy_form='stiffness')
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

    def test_neumann_contact_angle(self):
        # A grain boundary meeting an immobile substrate turns to 90 degrees
        angles = {}
        for cc in ('neumann', 'none'):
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
        self.assertGreater(angles['neumann'], 87.0)
        self.assertLess(angles['none'], angles['neumann'] - 3.0)

    def test_pinned_contact(self):
        # Boundaries pinned where they meet immobile walls: a tilted straight boundary
        # stays and a curved one relaxes to the straight segment between its ends
        def crossing(row, x):
            i = np.flatnonzero((row[:-1] > 0) & (row[1:] <= 0))[0]
            return x[i] + row[i] / (row[i] - row[i + 1])
        for shape, tol in (('tilted', 0.35), ('bump', 0.15)):
            sim = make_sim([48.0, 32.0], [48, 32], bc_x='Mirror', bc_y='Mirror', contact_condition='pinned')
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

    def test_immobile_gets_own_field(self):
        sim = make_sim([32.0, 32.0], [32, 32])
        labels = sim.do_voronoi_labels(10, seed=4)
        ids, field = sim.do_coloring(labels, immobile_ids=[3])
        f3 = field[ids == 3][0]
        self.assertEqual(np.sum(field == f3), 1)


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


if __name__ == '__main__':
    unittest.main()
