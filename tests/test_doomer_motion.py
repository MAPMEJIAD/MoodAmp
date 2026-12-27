import math
import unittest
from collections import deque
from types import SimpleNamespace

import numpy as np

from metal_girl.doomer import DoomerView, FOLDER
from metal_girl.doomer_motion import CHORDS, SeatedRig, chord_at, glance, stroke_at
from metal_girl.stage import V


class DoomerTimingTest(unittest.TestCase):
    def test_strum_crosses_strings_on_beats(self):
        for beat in (0., 1., 2., 11.):
            self.assertAlmostEqual(stroke_at(beat, .7, 1.), 0.)
            self.assertGreater(stroke_at(beat+.25, .7, 1.), 0.)
            self.assertLess(stroke_at(beat+.75, .7, 1.), 0.)
            self.assertEqual(stroke_at(beat+.25, .7, 0.), 0.)

    def test_progression_and_anticipation(self):
        self.assertEqual({chord_at(i*4., 2.)[0] for i in range(8)}, set(CHORDS))
        # At 60 BPM the anticipation window has a 0.38 beat floor.
        for rate, halfway in ((1., .19), (2., .31), (3.6, .558)):
            self.assertAlmostEqual(chord_at(4.-halfway, rate)[2], .5)
            self.assertAlmostEqual(chord_at(4.-.0001, rate)[2], 1., places=5)
            self.assertEqual(glance(4., rate), 1.)
            self.assertEqual(glance(15., rate), 0.)

    def test_smoke_follows_ember_and_resets_after_seek(self):
        view = SimpleNamespace(history=deque())
        for i in range(20):
            DoomerView.smoke_path(view, i*.1, V(i, 0., 0.))
        self.assertAlmostEqual(view.trail[0].x(), 19.)
        self.assertAlmostEqual(view.trail[-1].x(), 3.)
        DoomerView.smoke_path(view, .2, V(2., 0., 0.))
        self.assertTrue(all(p.x() == 2. for p in view.trail))


@unittest.skipUnless((FOLDER/'gopnik.npz').exists(), 'Build the seated character first')
class SeatedModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FOLDER/'gopnik.npz') as data:
            cls.rig = SeatedRig(data)

    def test_neck_contact_and_ember_attachment(self):
        r = self.rig
        shapes = set()
        for beat in range(0, 20, 4):
            joints, ember, chord, _ = r.sample(beat/2., beat, 2., .9, 1.)
            pose = dict(zip(r.bones, joints))
            self.assertTrue(pose['Guitar'].isIdentity())
            self.assertLess((pose['Head'].map(r.ember)-ember).length(), .00001)
            self.assertTrue(all(math.isfinite(x) for m in joints for x in m.copyDataTo()))
            tip = pose['Index3.L'].map(r.tails['Index3.L']) - r.p['Guitar']
            self.assertAlmostEqual(V.dotProduct(tip, r.y), -.032, places=4)
            self.assertGreater(V.dotProduct(tip, r.x), .41)
            self.assertLess(V.dotProduct(tip, r.x), .61)
            shapes.add(chord)
        self.assertEqual(len(shapes), 5)

    def test_only_the_picking_hand_swings(self):
        r = self.rig
        wrist = r.p['Hand.R']
        span = []
        for beat in np.arange(0., 1., .125):
            pose = dict(zip(r.bones, r.sample(.5, beat, 2., 1., 1.)[0]))
            for name in ('UpperArm.R', 'Forearm.R'):
                self.assertTrue(pose[name].isIdentity())
            hand = pose['Hand.R']
            self.assertLess((hand.map(wrist)-wrist).length(), .00001)
            span.append(hand.map(r.tails['Hand.R']).z())
        self.assertGreater(max(span)-min(span), .055)

    def test_equal_bone_lengths_during_chord_changes(self):
        r = self.rig
        for beat in np.arange(0., 20., .125):
            pose = dict(zip(r.bones, r.sample(beat/2, beat, 2., .7, 1.)[0]))
            for key in ('UpperArm', 'Forearm'):
                target = (r.tails[key+'.L'] - r.p[key+'.L']).length()
                self.assertTrue(.23 < target < .35)
                for side in ['.L', '.R']:
                    bone = key+side
                    m = pose[bone]
                    length = (m.map(r.p[bone])-m.map(r.tails[bone])).length()
                    self.assertAlmostEqual(length, target, places=5)
            elbow = r.p['Forearm.L']
            self.assertLess((pose['UpperArm.L'].map(elbow)-pose['Forearm.L'].map(elbow)).length(), .00001)

    def test_head_rotates_independently_of_neck_and_jacket(self):
        r = self.rig
        poses = [dict(zip(r.bones, r.sample(0., t, 2., .6, 1.)[0])) for t in (4., 13.)]
        self.assertNotEqual(poses[0]['Head'], poses[1]['Head'])
        for pose in poses:
            self.assertEqual(pose['Neck'], pose['Spine.5'])
            axis = pose['Neck'].map(r.tails['Neck']) - pose['Neck'].map(r.p['Neck'])
            self.assertAlmostEqual(axis.normalized().z(), 1., places=5)
        with np.load(FOLDER/'gopnik.npz') as data:
            # No triangle can bridge the independently posed head and collar.
            v = data['v_person']
            on_head = np.any((v[:,8:12]==r.bones.index('Head')) & (v[:,12:]>0.), axis=1)
            mask = on_head[data['i_person'].reshape(-1, 3)]
            self.assertFalse(np.any(mask.any(axis=1) & ~mask.all(axis=1)))

    def test_idle_keeps_hands_on_guitar(self):
        r = self.rig
        poses = [dict(zip(r.bones, r.sample(t, t*2, 2., 0., 0., idle=True)[0]))
                 for t in (0., 3., 6., 10.)]
        for k in ('Hand.L', 'Hand.R', 'Index3.L', 'Forearm.R'):
            self.assertTrue(all(p[k] == poses[0][k] for p in poses))


if __name__ == '__main__':
    unittest.main()
