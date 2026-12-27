import unittest

import numpy as np
from scipy.signal import find_peaks

from metal_girl.stage import concert_envelope


class ConcertLightingTests(unittest.TestCase):
    def test_single_hit_and_fade(self):
        levels = np.zeros((25,100))
        levels[18,25] = 2.
        cues = concert_envelope(levels)
        self.assertEqual(cues.argmax(),25)
        self.assertEqual(cues[25],1.)
        self.assertTrue(np.all(np.diff(cues[:26]) >= 0))
        self.assertTrue(np.all(np.diff(cues[25:]) <= 0))
        self.assertEqual(cues[50],0.)

    def test_double_kicks_and_transients_are_grouped(self):
        levels = np.zeros((25,500))
        levels[18,5::6] = 2.
        levels[24,9::8] = 3.
        cues = concert_envelope(levels)
        peaks = find_peaks(np.pad(cues,1))[0]
        self.assertGreater(len(peaks),1)
        self.assertTrue(np.all(np.diff(peaks)>=30))
        self.assertLessEqual(cues.max(),1.)

    def test_silence_and_short_clip(self):
        levels = np.zeros((19,12))
        self.assertFalse(concert_envelope(levels).any())
        for index in (0,11):
            levels[18] = 0.
            levels[18,index] = 3.
            self.assertEqual(concert_envelope(levels).argmax(),index)
