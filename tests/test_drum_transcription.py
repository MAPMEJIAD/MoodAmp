"""Neural kit timing, matching and choreography without mandatory model downloads."""
import threading
import unittest
from unittest.mock import Mock

import numpy as np

from metal_girl import drum_transcription as kit, rhythm
from metal_girl.drum_motion import ARMS, DrumTrack, joint_points, playable_columns


class KitTest(unittest.TestCase):
    def setUp(self):
        self.ad = np.zeros((500,5), 'f')
        self.p = np.zeros((500,8), 'f')
        self.v = np.zeros_like(self.p)
        self.energy = np.full((500,2), .01, 'f')

    def detect(self):
        return kit.classify(self.ad, self.p, self.v, self.energy)

    def track(self, hits):
        extra = kit.to_grid(hits,250,rhythm.WINDOW/(2*rhythm.RATE))
        levels = np.zeros((rhythm.CYMBALS.stop,250))
        levels[1] = 1
        levels[rhythm.KIT.start:rhythm.FILL+1] = extra[:5]
        levels[rhythm.CYMBALS] = extra[5:]
        return DrumTrack((np.arange(10)*.5,0,levels))

    def test_instrument_identity_unisons_and_velocity(self):
        self.ad[50,[0,1,4]] = .85
        self.ad[100,[0,2,4]] = .85
        self.p[51,6] = .9
        self.p[100,4] = .9
        self.v[51,6], self.v[100,4] = .85, .45
        hits = self.detect()
        self.assertAlmostEqual(hits[6,50],.85)
        self.assertAlmostEqual(hits[5,100],.45)
        track = self.track(hits)
        right,left = track.hands
        self.assertEqual([x[0] for x in right.events], ['crash','tom'])
        self.assertEqual([x[0] for x in left.events], ['snare','ride'])
        self.assertEqual(sum(len(x.times) for x in track.kicks),2)
        np.testing.assert_allclose(right.times,[.50,1.],atol=.011)
        for t in np.arange(.05,1.5,.015):
            bones,_ = track.pose(t,t*2,1.,1.)
            for side,sign in enumerate((-1,1)):
                for point in joint_points(bones,side):
                    self.assertGreater(sign*point.x(),0.)

    def test_hat_release_and_no_crash_invented_on_downbeat(self):
        self.ad[[50,100],3] = .9
        self.energy[50:54,1] = .1
        self.energy[100:117,1] = .1
        hits = self.detect()
        self.assertTrue(hits[3,50] and hits[4,100])
        track = self.track(hits)
        self.assertEqual(track.hands[1].open_hats,{1})
        self.assertGreater(track.hands[1].force(1),track.hands[1].force(0))
        self.assertFalse(track.metal['crash'].events)

    def test_double_pedal_and_roll_moves_to_toms(self):
        self.ad[50:122:9,0] = .8
        self.ad[50:86:9,1] = .9
        self.ad[86:122:9,2] = .9
        self.ad[131,4] = .85
        self.p[131,6] = .9
        track = self.track(self.detect())
        for foot,hand,targets in zip(track.kicks,track.hands,ARMS):
            self.assertEqual(len(foot.times),4)
            self.assertEqual(len(hand.rolls),4)
            self.assertEqual([x[0] for x in hand.events[:4]], ['snare']*2+['tom']*2)
            for t, (name,_) in zip(hand.times,hand.events):
                self.assertIn(name,targets[-1])
                self.assertEqual(hand.swing(t).start,name)
        self.assertEqual(len(track.metal['crash'].times),1)

    def test_reject_silence_and_ignore_unconfirmed_oaf_hits(self):
        self.p[:,1] = .9
        self.assertFalse(self.detect().any())
        self.ad[100] = 1
        self.energy[:] = 0
        self.assertFalse(self.detect().any())

    def test_only_weak_isolated_effects_are_skipped(self):
        cues = np.zeros((4,500))
        cues[1,[15,100,200,300,400,420]] = .4
        cues[0,100] = .3  # simultaneous
        cues[1,200] = .9  # strong
        rms = np.zeros(500)
        rms[300:370] = .2
        cols = playable_columns(cues, np.zeros(500), rms)
        np.testing.assert_equal(cols,[100,200,300,400,420])

    def test_stitch_and_cancel_at_chunk_boundary(self):
        x = np.zeros(kit.STEP*(kit.BLOCK+37)+5, 'f')
        x[kit.BLOCK*kit.STEP] = .85
        def ad_run(names,batch):
            a = batch['waveform'][0,::kit.STEP]
            return [np.tile(a[None,:,None],(1,1,5))]
        def oaf_run(names,batch):
            n = batch['waveform'].shape[1]//kit.STEP+1
            return [np.zeros((1,n,8),'f')]*2
        models = Mock(),Mock()
        models[0].run.side_effect = ad_run
        models[1].run.side_effect = oaf_run
        cancel = threading.Event()
        a,*_ = kit.predict(models,x,cancel,lambda x:None)
        np.testing.assert_equal(np.flatnonzero(a[:,0]),[kit.BLOCK])
        self.assertIsNone(kit.predict(models,x,cancel,lambda x:cancel.set()))
        self.assertEqual(models[0].run.call_count,3)

    @unittest.skipUnless(kit.available(), 'optional ONNX models')
    def test_real_models_on_silence(self):
        x = np.zeros(kit.SR*3,'f')
        raw = kit.predict(kit.sessions(),x,threading.Event(),lambda message:None)
        self.assertFalse(kit.classify(*raw).any())
