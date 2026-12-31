"""Regression tests for the score, independent of user music or model downloads."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from metal_girl import timeline
from metal_girl.bass_motion import BassTrack
from metal_girl.rhythm import FRET_POSITION, MIX_ROWS
from metal_girl.stage import Fretting, Matrix, V, instrument_pose


def fixture():
    beats = np.arange(.5,12.,.5)
    level = np.zeros((MIX_ROWS,600),dtype='f')
    level[0:2] = 1.
    level[6] = .86
    level[14,50:380] = 1.
    level[17] = .9
    level[16] = 1.
    level[FRET_POSITION] = 2.
    level[FRET_POSITION,100:] = 8.
    for i in (50,100,110,120,145,250):
        level[16,i:] = np.arange(600-i)/50
    return beats,0,level


class TimelineTests(unittest.TestCase):
    def stem_plan(self,envelope):
        beats,offset,l = fixture()
        levels = np.zeros((timeline.STEM_ROWS,len(envelope)))
        levels[:MIX_ROWS] = l
        levels[16] = 1.
        levels[FRET_POSITION] = 3.
        levels[MIX_ROWS] = envelope
        return timeline.score((beats,offset,levels),self.token).timeline

    def test_constant_pitch_repeated_picking(self):
        env = np.full(600,.08)
        env[100:140:4] = .13
        plan = self.stem_plan(env)
        self.assertEqual(len(plan.strokes),10)
        self.assertFalse(plan.guitar_events)
        for event in plan.strokes:
            self.assertEqual(event.technique,'tremolo')
            self.assertAlmostEqual(plan.stroke(event.time)[1],0.)
        self.assertLess(plan.stroke(plan.stroke_times[0]+.04)[1]*
                        plan.stroke(plan.stroke_times[1]+.04)[1],0.)

    def test_silence_sustain_and_cutoff_do_not_repeat(self):
        env = np.zeros(600)
        env[80:240] = np.linspace(.15,.06,160)
        plan = self.stem_plan(env)
        self.assertEqual(len(plan.strokes),1)
        self.assertEqual(plan.stroke(3.)[1],0.)
        self.assertFalse(self.stem_plan(np.zeros(600)).strokes)

    def test_short_decay_and_two_close_contacts(self):
        env = np.full(600,.02)
        for j in (100,113,126,180,184):
            env[j:j+3] = [.14,.13,.09]
        plan = self.stem_plan(env)
        self.assertEqual(plan.strokes[0].technique,'palm')
        self.assertNotIn('tremolo',[n.technique for n in plan.strokes])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cache = patch.object(timeline,'CACHE',Path(tmp.name))
        cache.start()
        self.addCleanup(cache.stop)
        self.token = threading.Event()
        self.grid = fixture()
        self.plan = timeline.score(self.grid,self.token).timeline

    def test_seekable_pick_contact_and_no_extra_strum(self):
        score = self.plan
        self.assertEqual(len(score.times),6)
        for t in reversed(score.times):
            self.assertLess(score.stroke(t-.012)[1]*score.stroke(t+.012)[1],0.)
            self.assertAlmostEqual(score.stroke(t)[1],0.)
            self.assertEqual(score.hands(t)[0],score.hands(t)[2].fret)
        self.assertEqual(score.stroke(4.),(0.,0.,0.,0.))
        self.assertEqual(score.stroke(9.),(0.,0.,0.,0.))
        self.assertGreater(score.stroke(7.4)[2],.9)
        self.assertNotEqual(score.stroke(score.times[0]-.08)[1],0.)

    def test_contact_against_authored_pickup_axis(self):
        for note in self.plan.guitar_events:
            distances = []
            for dt in (-.02,0.,.02):
                arm,wrist,mute,clearance = self.plan.stroke(note.time+dt)
                g,r,_ = instrument_pose(Matrix(),wrist,Fretting(),0.,
                                        arm=arm,mute=mute,clearance=clearance)
                tip = (g.inverted()[0]*r).map(V(.023846,-.161401,1.183862))
                self.assertTrue(-.187<tip.x()<-.123)
                distances.append(tip.z()-1.14-.37*(tip.x()+.03))
            self.assertLess(abs(distances[1]),.002)
            self.assertLess(distances[0]*distances[2],0.)

    def test_slide_ready_and_reconstructed_from_cache(self):
        with patch.object(timeline,'strikes',side_effect=AssertionError):
            cached = timeline.score(self.grid,self.token).timeline
        self.assertEqual(cached.guitar_events,self.plan.guitar_events)
        second = cached.guitar_events[1]
        self.assertGreater(second.fret,2)
        self.assertLess(second.start,second.ready)
        self.assertAlmostEqual(second.time-second.ready,.05)
        self.assertEqual(cached.hands(second.ready)[0],second.fret)
        self.assertEqual(cached.hands(second.time)[1],0.)
        self.grid[2][14] = 0.
        silent = timeline.score(self.grid,self.token).timeline
        self.assertFalse(silent.times)
        self.assertEqual(silent.stroke(1.),(0.,0.,0.,0.))

    def test_cancel_does_not_publish_new_score(self):
        self.token.set()
        self.grid[2][14] = 0.
        self.assertIs(timeline.score(self.grid,self.token),self.grid)

    def test_bass_only_corrects_existing_coincident_events(self):
        events = np.array([[.975,40.,.85,.5],[1.75,42.,.90,.3]])
        bass = BassTrack(events,shared=[(1.,1.02),(1.2,1.21),(1.75,1.76)])
        self.assertEqual(bass.times,[1.,1.75])
        self.assertEqual(events[0,0],.975)
        self.assertEqual(bass.events[0][0],1.)

    def test_identical_riff_recalls_grip(self):
        target = np.tile([3.,5.,8.,4.],3)
        chosen = timeline.fingering(target,np.arange(12)*.35,np.ones(12))
        self.assertEqual(chosen[:4],chosen[-4:])

    def test_short_clock_rewind_without_seek_signal(self):
        from types import SimpleNamespace
        from PySide6.QtWidgets import QApplication
        from metal_girl.stage import CharacterView
        app = QApplication.instance() or QApplication([])
        engine = SimpleNamespace(analysis_cancel=self.token,clock_anchor=True,
                                 audible_position=lambda: 2.25,signal_level=1.)
        view = CharacterView(engine)
        view.timer.stop()
        self.addCleanup(view.close)
        view.set_grid(self.token,timeline.score(self.grid,self.token))
        view.set_audio_state('PLAY')
        view.animate()
        engine.audible_position = lambda: 2.
        view.animate()
        self.assertAlmostEqual(view.last,2.)
        self.assertAlmostEqual(view.fret.position,self.plan.hands(2.)[0])
        self.assertIn('2.1',view.diagnostics)

    def test_distorted_riff_recovers_omitted_strokes_only_for_wrist(self):
        beats,offset,l = self.grid
        primary = self.plan.times
        l[9] = .94
        l[FRET_POSITION,145:250] = 4.+2.*np.sin(np.arange(105)*.26)
        score = timeline.score(self.grid,self.token).timeline
        self.assertEqual(score.times,primary)
        added = sorted(set(score.stroke_times)-set(primary))
        self.assertGreaterEqual(len(added),4)
        for t in added:
            self.assertAlmostEqual((t*4)%1.,0.)
            self.assertLess(score.stroke(t-.04)[1]*score.stroke(t+.04)[1],0.)
            self.assertGreaterEqual(min(abs(x-t) for x in primary),.155)
        l[14,150:245] = 0.
        silent = timeline.score(self.grid,self.token).timeline
        self.assertFalse(any(3.2<t<4.8 for t in silent.stroke_times))

    def test_distortion_alone_and_single_slide_do_not_create_strokes(self):
        l = self.grid[2]
        l[9] = 1.
        score = timeline.score(self.grid,self.token).timeline
        self.assertEqual(score.times,score.stroke_times)
