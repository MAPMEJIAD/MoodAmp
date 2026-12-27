import math
import unittest
from metal_girl.headcam import NodDetector, rest_measurement


class HeadcamTests(unittest.TestCase):
    def test_repeated_nods(self):
        for level, amplitude in enumerate((.5, 5, 11, 20)):
            detector = NodDetector()
            for i in range(125):
                t = i*.04
                detector.feed(t, 12+amplitude*math.sin(9*t))
            self.assertEqual(detector.current(t), level)
            self.assertEqual(detector.current(t+.90), 0)

    def test_single_look_down(self):
        detector = NodDetector()
        for i in range(100):
            detector.feed(i*.04, min(32,i,99-i))
            self.assertEqual(detector.current(i*.04), 0)

    def test_stop_with_face_visible(self):
        detector = NodDetector()
        for i in range(150):
            detector.feed(i*.04,20*math.sin(.4*i) if i<90 else 0.)
        self.assertEqual(detector.current(6.),0)

    def test_hidden_peak_every_cycle(self):
        detector = NodDetector()
        for i in range(175):
            t = i*.04
            pitch = 23*math.cos(math.tau*t)
            if pitch < 5:
                detector.feed(t, pitch)
            level = detector.current(t)
            if t > 3:
                self.assertEqual(level,3)
        self.assertEqual(detector.current(t+1),0)

    def test_covered_face_alone_is_not_a_nod(self):
        detector = NodDetector()
        for i in range(125):
            t = i*.04
            if i%25 < 12:
                detector.feed(t,5.)
            self.assertEqual(detector.current(t),0)

    def test_rest_with_slow_camera_outliers_and_missing_end(self):
        samples = [(i/6, 32 if i%15==0 else 10+i%2, 0.) for i in range(24)]
        self.assertEqual(rest_measurement(samples), (1,''))

    def test_rest_rejects_motion_and_short_bursts(self):
        for samples in ([], [(i/25,0,0) for i in range(35)],
                        [(i/20,12*math.sin(i/3),0) for i in range(100)]):
            value, reason = rest_measurement(samples)
            self.assertIsNone(value)
            self.assertTrue(reason)
