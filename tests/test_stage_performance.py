import unittest

import numpy as np

from metal_girl.audio import spectrum_levels
from metal_girl.charlie_model import stage_hardware


class StagePerformanceTest(unittest.TestCase):
    def test_spectrum_matches_original_bins(self):
        rng = np.random.default_rng(42)
        for size in (128, 513, 1024, 2048):
            for mono in (np.zeros(size), rng.standard_normal(size)):
                mag = np.abs(np.fft.rfft(mono * np.hanning(size)))
                edges = np.geomspace(1, len(mag)-1, 17).astype(int)
                peaks = np.array([mag[a:max(a+1,b)].max()
                                  for a,b in zip(edges, edges[1:])])
                np.testing.assert_allclose(spectrum_levels(mono), peaks/(peaks.max()+1e-9))

    def test_hardware_keeps_thin_strings_and_shared_endpoints(self):
        xyz = np.array([[.0001,0,0],[.0002,0,0],[.0001,0,.4],
                        [.01,0,0],[.0101,0,0],[.011,0,.002]], dtype='f')
        normals = np.ones_like(xyz)
        uv = xyz[:,:2]
        points, n, tex, faces = stage_hardware(
            xyz, normals, uv, np.array([0,1,2,3,4,5], dtype=np.uint32))
        np.testing.assert_array_equal(points[faces], xyz[:3])
        self.assertEqual(faces.dtype, np.uint32)
        self.assertEqual(len(n), len(tex))
        self.assertEqual(len(points), 3)
