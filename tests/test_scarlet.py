import unittest

import numpy as np
from metal_girl.bass_analysis import extract
from metal_girl.bass_motion import ARMS, LEGS, BassTrack
from metal_girl.rhythm import MIX_ROWS, STEM_ROWS
from PySide6.QtGui import QVector3D as V


class ScarletTests(unittest.TestCase):
    def test_fill_jump_lands_on_crash_even_in_deep_bow(self):
        from metal_girl.drum_motion import Lane
        hands = Lane(),Lane()
        for start,end in [(1.,'crash'),(3.,'hat'),(5.,'crash')]:
            for i,side in enumerate((0,0,1,0)):
                hands[side].add(start+.16*i,.9,'snare' if i<2 else 'tom')
            hands[0].add(start+.64,.9,end)
        hands[0].add(8.,1.,'crash')
        track = BassTrack()
        track.plan_fill_jumps(hands)
        np.testing.assert_allclose(track.fill_jumps,[1.64,5.64])
        for t in reversed(track.fill_jumps):
            for flourish in (0.,1.):
                self.assertAlmostEqual(track.footwork(t-.08,flourish)[1],.014)
                self.assertEqual(track.footwork(t,flourish)[:2],(0.,0.))
                self.assertGreater(track.footwork(t+.09,flourish)[2],.06)

    def test_independent_phrase_is_seekable_and_yields_to_shared_hits(self):
        from metal_girl.drum_performance import Performance
        beats = np.arange(32)*.5
        notes = np.array([(t,40.,.85,.3) for t in beats])
        track = BassTrack(notes,beats=beats)
        perf = Performance(None,(),())
        perf.landings = [4.,12.]
        self.assertEqual(perf.together(3.55),1.)
        self.assertEqual(perf.together(4.),1.)
        self.assertEqual(perf.together(4.28),1.)
        self.assertEqual(perf.together(6.),0.)
        before = track.own_phrase(6.,1.)
        self.assertGreater(before[0],.5)
        self.assertEqual(track.own_phrase(8.,1.)[0],0.)
        self.assertEqual(track.own_phrase(6.,1.),before)
        self.assertEqual(BassTrack(beats=beats).own_phrase(6.,1.)[0],0.)

    def test_stance_steps_out_once_and_keeps_both_ankles_connected(self):
        beats = np.arange(32)*.5
        levels = np.zeros((MIX_ROWS,800))
        levels[1] = 1.
        levels[4,200:600] = 3.
        levels[6,200:600] = .9
        notes = np.array([(t,40.,.85,.3) for t in beats])
        track = BassTrack(notes,levels,beats)
        self.assertEqual(track.stance(3.),(0.,0.))
        np.testing.assert_allclose(track.stance(3.66),(1.,0.),atol=1e-8)
        self.assertEqual(track.stance(4.),(1.,1.))
        self.assertEqual(track.stance(8.),(1.,1.))
        self.assertEqual(track.stance(13.),(0.,0.))
        for t in np.arange(3.,13.,1/60):
            bones = track.pose(t,2*t,1.,1.,track.own_phrase(t,1.))[0]
            soles = []
            for j,k,(hip,knee,ankle) in zip((7,9),(0,18),LEGS):
                self.assertLess((bones[j].map(knee)-bones[j+1].map(knee)).length(),1e-5)
                self.assertLess((bones[j+1].map(ankle)-bones[k].map(ankle)).length(),1e-5)
                soles.append(bones[k].map(V(ankle.x(),ankle.y(),0.)))
            if 4.<=t<=12.:
                self.assertAlmostEqual(soles[1].x()-soles[0].x(),.26,places=5)
                self.assertAlmostEqual(soles[0].z(),0.,places=5)
                self.assertAlmostEqual(soles[1].z(),0.,places=5)

    def test_existing_bow_keeps_its_cycle_across_ensemble_hit(self):
        from metal_girl.drum_performance import Performance
        beats=np.arange(32)*.5
        levels=np.zeros((MIX_ROWS,800))
        levels[1],levels[4],levels[6]=1.,3.,.9
        notes=np.array([(t,40.,.85,.3) for t in beats])
        track=BassTrack(notes,levels,beats)
        perf=Performance(None,(),())
        perf.landings=[6.]
        track.plan_handoffs(perf.landings)
        for t in (6.,5.2,5.7,6.35,6.9,8.):
            prep,hit=perf.ensemble(t)
            shared=(0.,0.,0.,hit-prep,0.,hit-prep,.1)
            result=track.performance_phrase(t,1.,shared,1.,perf.together(t),perf.landing_at(t))
            self.assertAlmostEqual(result[0],track.own_phrase(t,1.)[0])
            self.assertAlmostEqual(result[3],hit-prep)
            self.assertEqual(track.performance_phrase(t,1.,shared,0.,1.,6.),shared)

    def test_isolated_bass_timing_and_silence(self):
        times = np.arange(6000)/2000.
        hits = np.arange(.5,2.1,.5)
        signal = np.zeros_like(times)
        for t in hits:
            dt = np.maximum(0,times-t)
            signal += np.sin(2*np.pi*dt*55)*np.exp(-7*dt)*(dt<.36)
        events = extract(signal.astype('f'),True)
        np.testing.assert_allclose(events[:,0],hits,atol=.02)
        np.testing.assert_allclose(events[:,1],33,atol=1)
        self.assertEqual(len(extract(np.zeros(2000))),0)

    def test_no_plucking_on_kick_sweeps_or_silent_stem(self):
        t = np.arange(6000)/2000.
        audio = np.zeros_like(t)
        for hit in (.4,1.,1.4,1.9):
            dt = np.maximum(0,t-hit)
            audio += np.sin(2*np.pi*(45*dt+6*(1-np.exp(-21*dt))))*np.exp(-22*dt)
        self.assertEqual(len(extract(audio)),0)
        events = np.array([[.4,35,.9,.2]])
        self.assertFalse(BassTrack(events,np.zeros((STEM_ROWS,200))).times)

    def test_pluck_alternation_hold_and_seek(self):
        t = BassTrack(np.array([[.5,35,.9,.45],[1.,37,.8,.42],[1.5,38,.9,.2]]))
        self.assertEqual(t.pattern,[0,1,0])
        self.assertGreater(t.hands(.5)[-1][0],.5)
        self.assertGreater(t.hands(1.)[-1][1],.5)
        self.assertEqual(t.hands(.75)[-1],[0.,0.,0.])
        self.assertEqual(t.hands(2.)[3],0.)
        before = t.pose(.98,2.,1.,.8)
        t.pose(7.,14.,0.,0.)
        after = t.pose(.98,2.,1.,.8)
        for a,b in zip(before[0],after[0]):
            self.assertEqual(a.copyDataTo(),b.copyDataTo())

    def test_groove_arrives_on_attack_and_scales_with_tempo(self):
        notes = np.array([[1.,36,.9,.4]])
        moderate = BassTrack(notes,beats=np.arange(0.,6.,.5))
        fast = BassTrack(notes,beats=np.arange(0.,6.,.28))
        pace,peak = moderate.drive(1.,1.)
        self.assertGreater(peak,moderate.drive(.96,1.)[1])
        self.assertGreater(moderate.drive(.96,1.)[1],0.)
        self.assertGreater(peak,moderate.drive(1.05,1.)[1])
        self.assertGreater(pace,fast.drive(1.,1.)[0])
        self.assertGreater(pace,moderate.drive(1.,0.)[0])

    def test_note_release_does_not_bounce_hips_or_bass(self):
        dense = BassTrack(np.array([[t,35,.95,.08] for t in np.arange(.1,2.,.1)]))
        rest = BassTrack()
        for t in np.arange(.2,1.8,1/60):
            playing = dense.pose(t,2*t,1.,1.)[0]
            quiet = rest.pose(t,2*t,1.,1.)[0]
            for j in (1,2,7,9,11):
                self.assertEqual(playing[j].copyDataTo(),quiet[j].copyDataTo())

    def test_fold_follows_shared_accents_without_retiming_fingers(self):
        track = BassTrack(np.array([[.4,35,.95,.2]]))
        up,first,_ = track.pose(.4,1.,1.,1.,(1.,1.,-1.,0.))
        down,second,_ = track.pose(.4,1.,1.,1.,(1.,1.,1.,0.))
        self.assertEqual(first,second)
        self.assertEqual(up[0],down[0])
        self.assertEqual(up[1],down[1])
        self.assertNotEqual(up[3],down[3])
        for bones in (up,down):
            for j,(a,b,c) in zip((12,15),ARMS):
                self.assertLess((bones[j].map(b)-bones[j+1].map(b)).length(),1e-5)
                self.assertLess((bones[j+1].map(c)-bones[j+2].map(c)).length(),1e-5)

    @staticmethod
    def groove(interval=.5,kick=True,power=.91,stride=8):
        levels = np.zeros((MIX_ROWS,1501))
        levels[1],levels[4],levels[6] = 1.,3.,.9
        beats = np.arange(60)*interval
        attacks = beats[9::stride]
        if kick:
            levels[18,np.rint(attacks*50).astype(int)] = 2.
        events = np.array([[t,36,power,.24] for t in attacks])
        return BassTrack(events,levels,beats,offset=1)

    def test_accent_requires_kick_bass_and_recovery(self):
        self.assertFalse(self.groove(kick=False).accents)
        self.assertFalse(self.groove(power=.3).accents)
        track = self.groove()
        self.assertEqual(track.accents[:3],[(4.5,True),(12.5,False),(20.5,True)])
        self.assertFalse(any(jump for _,jump in self.groove(.4).accents))

    def test_three_grounded_rolls_then_rest(self):
        track = self.groove(power=.7,stride=2)
        self.assertEqual(track.heel_repeats[:2],[5.5,6.5])
        self.assertEqual(track.footwork(7.5-.16),(0.,0.,0.,0.))
        for at in (4.5,5.5,6.5):
            self.assertAlmostEqual(track.footwork(at-.16)[0],1.)
            self.assertEqual(track.footwork(at)[:3],(0.,0.,0.))
            self.assertLessEqual(track.footwork(at)[3],1. if at==4.5 else .46)
            for t in np.arange(at-.45,at+.39,1/60):
                foot = track.pose(t,2*t-1,1.,1.)[0][0]
                self.assertAlmostEqual(foot.map(V(.05,-.074,0.)).z(),0.,places=6)

    def test_rolls_stop_on_missing_accent_fast_groove_or_jump(self):
        self.assertFalse(self.groove(power=.7,stride=4).heel_repeats)
        self.assertFalse(self.groove(interval=.36,stride=2).heel_repeats)
        track = self.groove(stride=2)
        self.assertTrue(track.accents[0][1])
        self.assertGreater(track.heel_repeats[0],track.accents[1][0])

    def test_roll_does_not_cut_off_first_bend(self):
        track = self.groove(interval=.45,stride=2)
        at = track.heel_repeats[0]-.44
        before = track.footwork(at-.00001)[3]
        after = track.footwork(at+.00001)[3]
        self.assertGreater(before,.4)
        self.assertAlmostEqual(before,after,places=4)

    def test_heel_roll_and_jump_land_on_the_downbeat(self):
        toe,heel = V(.05,-.074,0.),V(.05,.03,0.)
        track = self.groove()
        for at,jump in track.accents:
            def feet(dt,depth=0.):
                t = at+dt
                return track.pose(t,2*t-1,1.,1.,(depth,1.,1.,0.))[0][0]
            raised = feet(-.226 if jump else -.16)
            self.assertLess((raised.map(toe)-toe).length(),1e-6)
            self.assertGreater(raised.map(heel).z(),.034)
            self.assertAlmostEqual(feet(-.113).map(toe).z(),.032 if jump else 0.,places=6)
            self.assertTrue(feet(0.).isIdentity())
            self.assertAlmostEqual(track.footwork(at)[3],1.)
            self.assertTrue(feet(-.08,1.).isIdentity())
            self.assertEqual(track.footwork(at+1.),(0.,0.,0.,0.))

    def test_groove_leg_contacts_through_takeoff_and_landing(self):
        track = self.groove()
        for t in np.arange(4.,8.5,1/60):
            bones = track.pose(t,2*t-1,1.,1.)[0]
            for j,(hip,knee,ankle) in zip((7,9),LEGS):
                self.assertLess((bones[j].map(knee)-bones[j+1].map(knee)).length(),1e-5)
                self.assertLess((bones[j+1].map(ankle)-bones[0].map(ankle)).length(),1e-5)
                self.assertLess((bones[j].map(hip)-bones[1].map(hip)).length(),1e-5)

    def test_rig_contacts(self):
        notes = np.array([[t,30+(i%24),.83,.2] for i,t in enumerate(np.arange(.1,10,.17))])
        track = BassTrack(notes)
        for t in np.arange(0,10,.04):
            bones,_,_ = track.pose(t,t*2,1.,1.)
            self.assertTrue(bones[0].isIdentity())
            for j,(a,b,c) in zip((7,9,12,15),LEGS+ARMS):
                self.assertLess((bones[j].map(b)-bones[j+1].map(b)).length(),1e-5)
                for k,v,w in ((j,a,b),(j+1,b,c)):
                    self.assertAlmostEqual((bones[k].map(v)-bones[k].map(w)).length(),
                                           (v-w).length(),places=5)
