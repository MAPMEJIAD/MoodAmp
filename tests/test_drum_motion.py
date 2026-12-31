import unittest

import numpy as np
from scipy.signal import butter, sosfilt

from metal_girl import rhythm
from metal_girl.paths import ASSETS
from metal_girl.drum_motion import (ARMS, SETBACK, SHAFT, FULCRUM, CONTACT_ANGLES,
                                    LEFT_HEADS, joint_points, DrumTrack, Lane, Matrix, arm, rotate, V)


class DrumTests(unittest.TestCase):
    def test_isolated_attacks(self):
        sr = rhythm.RATE
        audio = np.zeros(6*sr, dtype='f')
        rng = np.random.default_rng(42)
        t = np.arange(sr//5)/sr

        def tone(freq, decay):
            return np.exp(-t*decay)*np.sin(2*np.pi*t*freq)

        def noise(lo, hi, decay):
            filt = butter(3, [lo,hi], btype='bandpass', fs=sr, output='sos')
            return np.exp(-t*decay)*sosfilt(filt, rng.standard_normal(len(t)))

        for j in range(1,21):
            start = sr*j//4
            pulse = [tone(69,28),noise(4000,5200,46),
                     tone(210,30)+noise(950,5000,27),tone(270,21)][j%4]
            audio[start:start+len(t)] += .28*pulse
        lanes = rhythm.beat_map(rhythm.features(audio))[2][rhythm.KIT]
        for lane, offset in zip(lanes, [1.,.5,.25,.75]):
            markers = np.flatnonzero(lane)/50+rhythm.WINDOW/(2*sr)
            np.testing.assert_allclose(markers,np.arange(5)+offset,atol=.03)

    def test_reach_at_contact(self):
        for side, (a,b,c,tip,_,surfaces) in enumerate(ARMS):
            for name,contact in surfaces.items():
                with self.subTest(side=side, target=name):
                    lane = Lane()
                    lane.add(1.,.8,name)
                    base = Matrix()
                    base.translate(0.,SETBACK,0.)
                    base *= rotate(V(0,1.54,.75),6.,2.,-1.)
                    upper,fore,grip,stick = arm(side,base,lane.swing(1.))
                    forward = fore.mapVector(c-b).normalized()
                    direction = stick.mapVector(SHAFT[side]).normalized()
                    self.assertLess(direction.y(),-.45)
                    self.assertGreater(V.dotProduct(direction,forward),.69)
                    self.assertAlmostEqual(np.degrees(np.arcsin(direction.z())),
                                           CONTACT_ANGLES[side][name],places=4)
                    if name in ('snare','tom'):
                        self.assertGreater(fore.map(c).z(),contact.z())
                    upper_axis = upper.mapVector(b-a)
                    self.assertLess(upper_axis.z(),-abs(upper_axis.x()))
                    self.assertLess((stick.map(tip)-contact).length(),.001)
                    self.assertLess((grip.map(c)-fore.map(c)).length(),.001)
                    self.assertLess((fore.map(b)-upper.map(b)).length(),.001)
                    self.assertLess((base.map(a)-upper.map(a)).length(),.001)

    def test_rebound_and_cross_kit_transitions(self):
        base = Matrix()
        base.translate(0.,SETBACK,0.)
        for side, (a,b,c,tip,_,surfaces) in enumerate(ARMS):
            for start in surfaces:
                for end in surfaces:
                    lane = Lane()
                    lane.add(1.,.8,start)
                    lane.add(1.16,.85,end)
                    positions = []
                    for t in np.linspace(1.,1.16,21):
                        upper,fore,grip,stick = arm(side,base,lane.swing(t))
                        self.assertLess((grip.map(c)-fore.map(c)).length(),.001)
                        self.assertLess((fore.map(b)-upper.map(b)).length(),.001)
                        self.assertLess(upper.mapVector(b-a).z(),-.15)
                        shaft = stick.mapVector(SHAFT[side])
                        forward = fore.mapVector(c-b).normalized()
                        self.assertGreater(V.dotProduct(shaft,forward),.69)
                        pivot = FULCRUM[side]
                        self.assertLess((grip.map(pivot)-stick.map(pivot)).length(),.00001)
                        self.assertAlmostEqual((grip.map(pivot)-stick.map(tip)).length(),.48,places=5)
                        # Each link and both ends of the stick stay on
                        # the player's own side throughout the transfer.
                        butt = stick.map(tip-.53*SHAFT[side])
                        for point in (upper.map(b),fore.map(c),grip.map(pivot),stick.map(tip),butt):
                            self.assertGreater((1 if side else -1)*point.x(),0.)
                        positions.append(stick.map(tip).toTuple())
                    steps = np.diff(positions,axis=0)
                    self.assertLess(np.linalg.norm(steps,axis=1).max(),.10)
                    self.assertGreater(positions[10][2],np.mean([positions[0][2],positions[-1][2]]))

    def test_hands_stay_out_front_even_when_leaning(self):
        for side, (a,b,c,_,_,surfaces) in enumerate(ARMS):
            for start in surfaces:
                for end in surfaces:
                    track = DrumTrack()
                    track.hands[side].add(1.,1.,start)
                    track.hands[side].add(1.4,1.,end)
                    for t in np.linspace(.7,1.7,41):
                        # Include the ready pose, a full rebound and both contacts.
                        joints,_ = track.pose(t,(t-1.)/.4,1.,1.)
                        upper,fore = joints[4+3*side:6+3*side]
                        shoulder = joints[23+side].map(a)
                        self.assertLess((upper.map(a)-shoulder).length(),.00001)
                        elbow = upper.map(b)
                        wrist = fore.map(c)
                        self.assertLess(elbow.y(),shoulder.y())
                        wind = side and track.hands[side].crash_sweep(t)
                        if side==0 and track.hands[0].crash_sweep(t):
                            self.assertLess(elbow.x(),shoulder.x())
                            self.assertLess(wrist.y(),shoulder.y()-.12)
                        elif wind:
                            self.assertGreater(elbow.x(),shoulder.x())
                            self.assertLess(wrist.y(),shoulder.y()-.16)
                        else:
                            self.assertLess(elbow.z(),shoulder.z()-.119)
                            self.assertLess(wrist.y(),shoulder.y()-.28)
                        self.assertAlmostEqual((elbow-shoulder).length(),(b-a).length(),places=5)
                        self.assertAlmostEqual((wrist-elbow).length(),(c-b).length(),places=5)

    def test_build_widens_strokes_without_retiming_hits(self):
        delay = rhythm.WINDOW/(2*rhythm.RATE)
        beats = np.arange(17)*.5+delay
        levels = np.zeros((rhythm.MIX_ROWS,420))
        levels[1] = 1.
        levels[4] = 3.
        levels[0] = .9
        levels[26,25::25] = 1.
        levels[27,200] = 1.
        grid = beats,0,levels
        regular = DrumTrack(grid)
        self.assertFalse(any(h.windups for h in regular.hands))
        levels[4,:200] = 2.
        levels[0,:200] = .48
        wide = DrumTrack(grid)
        t = 4.+delay
        for side,hand in enumerate(wide.hands):
            self.assertEqual(hand.times,regular.hands[side].times)
            self.assertIn(hand.times.index(t),hand.windups)
            def sample(track,dt):
                bones,_ = track.pose(t+dt,2*dt,1.,1.)
                return joint_points(bones,side)[2]
            peak = sample(wide,-.18)
            self.assertGreater(peak.z(),sample(regular,-.18).z()+.05)
            name = hand.events[hand.times.index(t)][0]
            if name=='crash' and hand.crash_sweep(t):
                self.assert_crash_rim(sample(wide,0.))
            else:
                self.assertLess((sample(wide,0.)-ARMS[side][-1][name]).length(),.001)

            self.assertEqual(sample(wide,-.18),peak)

    def assert_crash_rim(self,tip):
        # Measured outer edge facing Roxy, with clearance for the tip cap.
        self.assertLess((tip-V(-.80852,.753,1.6943)).length(),.001)

    def test_shared_head_pulse_follows_crash_even_off_beat(self):
        track = DrumTrack()
        self.assertEqual(track.head_pulse(1.,2.,1.,1.), (0.,0.))
        track.performance.drive = np.full(150,2.)
        hit = 1.17
        track.hands[0].add(hit,1.,'crash')
        for phase in (.1,.6):
            def pulse(t):
                weight,value = track.head_pulse(t,phase,1.,1.)
                self.assertEqual(weight,1.)
                return value
            self.assertLess(pulse(hit-.176),-.8)
            self.assertGreater(pulse(hit),.85)
            self.assertGreater(pulse(hit),pulse(hit-.05))
            self.assertGreater(pulse(hit),pulse(hit+.10))

    def test_crash_nod_peaks_at_contact_and_eases_for_fast_hits(self):
        track = DrumTrack()
        lane = track.hands[0]
        lane.add(1.,1.,'crash')
        lane.add(1.7,1.,'crash')
        def pitch(t):
            bones,_ = track.pose(t,2*t,1.,1.)
            return np.degrees(np.arcsin(-bones[2].mapVector(V(0,0,1)).y()))
        for hit in lane.times:
            self.assertTrue(-15.<pitch(hit-.176)<-10.)
            self.assertGreater(pitch(hit),55.)
            self.assertGreater(pitch(hit),pitch(hit+.10))
            self.assertGreater(pitch(hit),pitch(hit-.05))
        lane.add(1.85,1.,'crash')
        self.assertEqual(lane.crash_nod(1.85)[1],0.)

    def test_crash_wrist_lags_forearm_and_hits_near_edge(self):
        track = DrumTrack()
        lane = track.hands[0]
        lane.add(1.,.9,'crash')
        lane.add(1.45,.9,'snare')

        def sample(t):
            joints,_ = track.pose(t,t*2,1.,1.)
            elbow,wrist,tip = joint_points(joints,0)
            shoulder = joints[4].map(ARMS[0][0])
            cosine = V.dotProduct((elbow-shoulder).normalized(),(wrist-elbow).normalized())
            return np.degrees(np.arccos(cosine)),wrist,tip

        bent,hand,back = sample(.72)
        self.assertTrue(80. < bent < 100.)
        self.assertGreater(back.y(),hand.y())
        # The hand is already falling while the tip is still rising.
        _,high,early = sample(.81)
        _,falling,late = sample(.88)
        self.assertLess(falling.z(),high.z())
        self.assertGreater(late.z(),early.z())
        angle,wrist,tip = sample(1.)
        self.assertTrue(85. < angle < 105.)
        self.assertGreater(sample(.99)[2].z(),tip.z())
        self.assert_crash_rim(tip)
        # A small wrist dip absorbs the strike while the stick rebounds.
        recovery = [sample(t) for t in np.linspace(1.,1.12,25)]
        dip = wrist.z()-min(hand.z() for _,hand,_ in recovery)
        self.assertTrue(.005 < dip < .05)
        self.assertGreaterEqual(min(end.z() for _,_,end in recovery),tip.z()-.005)
        self.assertGreater(sample(1.06)[2].z(),tip.z())
        self.assertLess((sample(1.45)[2]-ARMS[0][-1]['snare']).length(),.001)
        lane.add(1.60,.9,'crash')
        self.assertIsNone(lane.crash_sweep(1.55))

    def test_hammer_profile(self):
        track = DrumTrack()
        lane = track.hands[0]
        lane.add(.65,1.,'snare')
        lane.plan_windups([(0.,.65)])
        def pose(t):
            return track.pose(t,0.,0.,0.)[0]
        for t,angle in [(0,20),(.2,50),(.4,75),(.5,65),(.6,30),(.65,-10),
                        (.72,15),(.85,30),(1.,20)]:
            v = pose(t)[21].mapVector(SHAFT[0])
            self.assertAlmostEqual(np.degrees(np.arcsin(v.z())),angle,places=3)
        for fps in (60,120,240):
            pts = np.array([[p.toTuple() for p in joint_points(pose(i/fps),0)]
                            for i in range(fps+1)])
            hit = round(.65*fps)
            elbow,wrist,tip = pts.transpose(1,0,2)
            steps = np.diff(tip,axis=0)
            self.assertEqual(np.linalg.norm(steps,axis=1).argmax(),hit-1)
            self.assertEqual(tip[:,2].argmin(),hit)
            self.assertGreater(steps[hit,2],0.)
            self.assertLess(wrist[:,2].argmax(),tip[:,2].argmax())
            self.assertGreater(np.ptp(tip[:,2]),2*np.ptp(wrist[:,2]))
            # Breathing moves the collar slightly between strokes.
            np.testing.assert_allclose(pts[0],pts[-1],atol=.004)
            np.testing.assert_allclose(tip[0],tip[-1],atol=.0003)

    def test_butt_caps_end_inside_the_grip(self):
        from metal_girl.drum_renderer import fit_stick_handles
        with np.load(ASSETS/'drums'/'stage_kit.npz') as data:
            vertices = data['vertices']
        fit_stick_handles(vertices)
        for side in range(2):
            stick = vertices[(vertices[:,11]==6)&(vertices[:,8]==6+3*side),:3]
            axis = np.array(SHAFT[side].toTuple())
            along = (stick-np.array(FULCRUM[side].toTuple())) @ axis
            self.assertAlmostEqual(along.min(),-.05,places=5)
            self.assertAlmostEqual(along.max(),.48,places=3)

    def test_cap_clearance_on_sloped_heads(self):
        # Stage mesh planes at the two snare and rack tom contact points.
        heights = ((1.139995,1.234517),(1.172224,1.229174))
        normals = ((-.230209,.273804,1.),(0.,.575257,1.))
        with np.load(ASSETS/'drums'/'stage_kit.npz') as data:
            vertices = data['vertices']
        from metal_girl.drum_renderer import fit_stick_handles
        fit_stick_handles(vertices)
        for side in range(2):
            stick = vertices[(vertices[:,11]==6)&(vertices[:,8]==6+3*side),:3]
            for j,name in enumerate(('snare','tom')):
                track = DrumTrack()
                lane = track.hands[side]
                lane.add(.65,1.,name)
                lane.plan_windups([(0.,.65)])
                x,y,_ = ARMS[side][-1][name].toTuple()
                center = (x,y,heights[side][j])
                for t in (.649,.65,.651):
                    bones,_ = track.pose(t,0.,0.,0.)
                    mat = np.array(bones[21+side].copyDataTo()).reshape(4,4)
                    offset = stick@mat[:3,:3].T + mat[:3,3] - center
                    gap = (offset@normals[j]).min()
                    if t == .65:
                        self.assertTrue(0. <= gap < .0003)
                    else:
                        self.assertGreater(gap,.001)

    def test_drop_requires_drums_and_respects_offset(self):
        beats = np.arange(15)*.5+rhythm.WINDOW/(2*rhythm.RATE)
        levels = np.zeros((rhythm.MIX_ROWS,380))
        levels[1] = 1.
        levels[26,[50,100,150,200]] = 1.
        levels[22,245:] = 1.
        grid = beats,2,levels
        self.assertFalse(DrumTrack(grid).hands[0].windups)
        levels[25,250] = 1.
        self.assertEqual(set(DrumTrack(grid).hands[0].windups),{2,3})
        levels[22] = 0.
        self.assertEqual(set(DrumTrack(grid,[(4,8)]).hands[0].windups),{2,3})

    def test_no_large_swings_during_fast_rolls_or_repeated_hats(self):
        for name,step in [('snare',.125),('hat',.5)]:
            lane = Lane()
            for t in np.arange(0.,3.1,step):
                lane.add(t,1.,name)
            lane.plan_windups([(1.,3.)])
            self.assertFalse(lane.windups)

    def test_open_handed_playing(self):
        for delay in (-6,0,6):
            levels = np.zeros((rhythm.MIX_ROWS,200))
            levels[1] = 1.
            levels[27,10:150:12] = .7
            levels[26,np.arange(34,150,24)+delay] = .8
            track = DrumTrack((np.arange(8)*.5,0,levels))
            right,left = track.hands
            self.assertEqual([name for name,_ in right.events],['snare']*5)
            self.assertEqual([name for name,_ in left.events],['hat']*12)
            self.assertEqual(track.metal['hat'].times,left.times)
            for t in np.arange(0.,3.2,.01):
                bones,_ = track.pose(t,2*t,1.,1.)
                for side,sign in enumerate((-1,1)):
                    elbow,wrist,tip = joint_points(bones,side)
                    grip = bones[6+3*side].map(FULCRUM[side])
                    for point in (elbow,wrist,grip,tip):
                        self.assertGreater(sign*point.x(),0.)

    def test_detect_roll_before_onsets_are_thinned(self):
        source = np.zeros((13,600),dtype='f')
        kit = np.zeros((4,600),dtype='f')
        hits = np.arange(120,240,9)
        source[2] = .1
        source[10:13,hits] = .6
        kit[1,hits[::2]//2*2] = .8
        np.testing.assert_array_equal(np.flatnonzero(rhythm.snare_runs(source,kit)),hits//2*2)
        kit[0,hits] = 1.
        self.assertFalse(rhythm.snare_runs(source,kit).any())
        kit[0] = 0.
        source[10] = 0.
        self.assertFalse(rhythm.snare_runs(source,kit).any())

    def test_flick_roll_reserves_both_hands_but_not_feet(self):
        levels = np.zeros((rhythm.MIX_ROWS,300))
        levels[1] = 1.
        hits = np.arange(100,160,5)
        levels[rhythm.FILL,hits] = .9
        levels[25,hits[::3]] = .85
        levels[27,hits] = 1.
        levels[27,175] = .6
        track = DrumTrack((np.arange(12)*.5,0,levels))
        self.assertEqual(sum(len(k.times) for k in track.kicks),4)
        self.assertEqual(len(track.metal['hat'].times),1)
        for i,j in enumerate(hits):
            side = i%2
            t = j/50+rhythm.WINDOW/(2*rhythm.RATE)
            self.assertEqual(track.hands[side].times[i//2],t)
            bones,_ = track.pose(t,t*2,1.,.5)
            self.assertLess((joint_points(bones,side)[2]-ARMS[side][-1]['snare']).length(),.001)
        hand = track.hands[0]
        t = hand.times[2]
        self.assertGreater(hand.swing(t+.112).arc,.5)
        self.assertGreater(hand.swing(t+.082).forearm,hand.swing(t+.112).forearm)
        self.assertGreater(hand.swing(t+.002).arc,0.)

    def test_central_run_keeps_cymbal_windup(self):
        lane = Lane()
        for t,name in [(1.,'snare'),(1.3,'tom'),(1.6,'tom'),(2.4,'crash')]:
            lane.add(t,1.,name)
        for t in (1.15,1.45):
            stroke = lane.swing(t)
            self.assertEqual(lane.central_run(t,stroke),1.)
            self.assertGreater(stroke.forearm,0.)
            self.assertGreater(stroke.arc,0.)
        self.assertEqual(lane.central_run(2.2,lane.swing(2.2)),0.)
        self.assertIsNotNone(lane.crash_sweep(2.2))

    def test_compact_roll_and_whole_body_accents(self):
        for step in (9,5):
            levels = np.zeros((rhythm.MIX_ROWS,300))
            levels[1],levels[4] = 1.,3.
            hits = np.arange(100,190,step)
            levels[rhythm.FILL,hits] = 1.
            levels[25,hits[::3]] = 1.
            track = DrumTrack((np.arange(12)*.54,0,levels))
            self.assertGreaterEqual(np.diff(track.performance.times).min(),.35)
            pitch,yaw,angle,grip = [],[],[],[]
            for t in np.arange(2.15,3.55,.01):
                bones,_ = track.pose(t,t/.54,1.,1.)
                eyes = bones[2].map(V(0,1.31,1.76))
                grip.append(bones[6].map(FULCRUM[0]).z()-eyes.z())
                angle.append(np.degrees(np.arcsin(bones[21].mapVector(SHAFT[0]).normalized().z())))
                pitch.append(np.degrees(np.arcsin(-bones[1].mapVector(V(0,0,1)).y())))
                yaw.append(np.degrees(np.arcsin(bones[1].mapVector(V(1,0,0)).y())))
                self.assertEqual(bones[20].map(V()),V(0.,SETBACK,0.))
            self.assertTrue(20. < max(pitch) < 25.)
            self.assertLess(max(abs(v) for v in yaw),5.)
            if step==9:
                self.assertLess(max(grip),-.025)
                self.assertTrue(50.<max(angle)<75.)
            else:
                self.assertLess(max(grip),-.10)
                self.assertLess(max(angle),52.)

    def test_ride_after_rest_and_follow_through(self):
        track = DrumTrack()
        lane = track.hands[1]
        lane.add(1.,.9,'ride')
        lane.add(1.45,.9,'snare')

        def sample(t):
            joints,_ = track.pose(t,2*t,1.,1.)
            return joints[7].map(ARMS[1][0]), *joint_points(joints,1)

        shoulder,elbow,wrist,tip = sample(.73)
        cosine = V.dotProduct((elbow-shoulder).normalized(),(wrist-elbow).normalized())
        # Mirror the opposite cymbal's compact arc, not the former
        # straight overhead reach.
        self.assertTrue(75. < np.degrees(np.arccos(cosine)) < 125.)
        self.assertLess(elbow.z(),shoulder.z()-.12)
        self.assertLess(wrist.z(),shoulder.z()+.24)
        self.assertGreater(tip.z(),wrist.z()+.20)
        at_hit = sample(1.)
        self.assertLess((at_hit[-1]-ARMS[1][-1]['ride']).length(),.001)
        below = sample(1.07)
        self.assertGreater(below[-1].z(),at_hit[-1].z())
        self.assertLess(below[-2].z(),at_hit[-2].z())
        self.assertLess((sample(1.45)[-1]-ARMS[1][-1]['snare']).length(),.001)
        lane.add(1.6,.9,'ride')
        self.assertIsNone(lane.crash_sweep(1.55))

    def test_ride_transition_and_pedal_preparation(self):
        track = DrumTrack()
        for t in (.25,.49,.65,.82,1.):
            track.hands[0].add(t,.68,'snare')
        track.hands[1].add(.33,.9,'ride')
        track.hands[1].add(.92,.9,'snare')
        track.kicks[0].add(.92,1.)
        for t in np.arange(.33,.92,.004):
            bones,_ = track.pose(t,2*t,1.,.8)
            grips = [bones[6+3*i].map(FULCRUM[i]) for i in range(2)]
            self.assertGreater((grips[0]-grips[1]).length(),.145)
            tip = joint_points(bones,1)[2]
            for center,normal,radius,clearance in LEFT_HEADS:
                height = V.dotProduct(tip-center,normal)
                if (tip-center-normal*height).length() < radius:
                    self.assertGreaterEqual(height,clearance-.0001)
        self.assertLess(track.kicks[0].pedal(.88),track.kicks[0].pedal(.92))
        self.assertGreater(track.kicks[0].pedal(.88),0.)
        self.assertEqual(track.kicks[0].pedal(1.2),0.)

    def test_fill_alternates_and_gaze_leads_shoulder_turn(self):
        levels = np.zeros((rhythm.MIX_ROWS,200))
        levels[1] = 1.
        levels[28,[25,37,49,61]] = 1.
        track = DrumTrack((np.arange(8)*.5,0,levels))
        self.assertEqual([len(h.times) for h in track.hands],[2,2])
        for side,name,sign in [(0,'crash',-1),(1,'ride',1)]:
            track = DrumTrack()
            track.hands[side].add(1.,1.,name)
            joints,_ = track.pose(.74,0.,0.,0.)
            forward = V(0.,-1.,0.)
            self.assertGreater(sign*joints[2].mapVector(forward).x(),
                               sign*joints[1].mapVector(forward).x()+.05)

    def test_slow_hats_do_not_return_to_snare(self):
        lane = Lane()
        lane.add(1.,.6,'hat')
        lane.add(1.68,.7,'hat')
        self.assertEqual(lane.swing(1.34)[:2], ('hat','hat'))

    def test_double_kick_and_seek(self):
        beats = np.arange(10)*.5
        levels = np.zeros((rhythm.MIX_ROWS,250))
        levels[1] = 1.
        levels[25,[25,31,37,43]] = .9
        levels[26,25] = .7
        levels[27,25] = .8
        track = DrumTrack((beats,0,levels))
        self.assertEqual([len(lane.times) for lane in track.kicks],[2,2])
        self.assertEqual([lane.events[0][0] for lane in track.hands],['snare','hat'])
        def snapshot():
            bones, pulses = track.pose(.55,1.1,1.,.9)
            self.assertGreater(pulses[0],0.)
            self.assertEqual(pulses[1],0.)
            self.assertNotEqual(bones[2],bones[3])
            return [bone.copyDataTo() for bone in bones]

        before = snapshot()
        track.pose(3.,6.,1.,.5)
        self.assertEqual(before,snapshot())

    def test_shared_windup_waits_for_the_actual_riff(self):
        delay = rhythm.WINDOW/(2*rhythm.RATE)
        beats = np.arange(16)*.5+delay
        levels = np.zeros((rhythm.MIX_ROWS,400))
        levels[1] = 1.
        levels[4,100:] = 3.
        levels[0,100:] = .9
        levels[26,100] = 1.  # early pickup without guitar
        levels[25,120::25] = 1.
        levels[27,120::25] = 1.
        grid = beats,0,levels
        self.assertFalse(DrumTrack(grid).performance.landings)
        levels[14,119:] = 1.
        track = DrumTrack(grid)
        hit = 2.4+delay
        np.testing.assert_allclose(track.performance.landings,[hit])
        self.assertEqual(track.performance.ensemble(hit-.19),(1.,0.))
        self.assertEqual(track.performance.ensemble(hit),(0.,1.))
        self.assertEqual(track.performance.ensemble(hit+.5),(0.,0.))
        self.assertIn(hit,track.kicks[0].times)

    def test_heavy_headbang_hair_follow_through_and_seek(self):
        delay = rhythm.WINDOW/(2*rhythm.RATE)
        beats = np.arange(16)*.5+delay
        levels = np.zeros((rhythm.MIX_ROWS,400))
        levels[1] = levels[14] = 1.
        levels[4] = 3.
        levels[25,25:350:6] = 1.
        levels[26,25:350:25] = 1.
        track = DrumTrack((beats,0,levels))
        swings = track.performance.bangs
        self.assertGreater(len(swings),4)
        self.assertGreaterEqual(min(np.diff(swings)),.65-1e-8)
        hit = swings[3]
        def angles(t):
            bones,_ = track.pose(t,(t-delay)*2,1.,1.)
            directions = [bones[j].mapVector(V(0,0,1)) for j in (2,3,17)]
            return np.degrees([np.arctan2(-v.y(),v.z()) for v in directions])
        start = angles(hit-.145)
        impact = angles(hit+.04)
        rebound = angles(hit+.17)
        self.assertGreater(impact[0]-start[0],38.)
        self.assertGreater(impact[0]-min(impact[1:]),7.)
        self.assertGreater(max(rebound[1:])-rebound[0],5.)
        self.assertGreater(abs(impact[1]-impact[2]),1.)
        np.testing.assert_array_equal(impact,angles(hit+.04))
        levels[4] = 0.
        self.assertFalse(DrumTrack((beats,0,levels)).performance.bangs)

    def test_quiet_gap_has_a_glance_without_a_drum_stroke(self):
        levels = np.zeros((rhythm.MIX_ROWS,500))
        levels[1] = 1.
        levels[4] = 3.
        levels[26,[20,450]] = 1.
        track = DrumTrack((np.arange(20)*.5,0,levels))
        yaw = []
        for t in np.arange(1.5,7.5,.1):
            bones,pedals = track.pose(t,2*t,1.,1.)
            face = bones[2].mapVector(V(0.,-1.,0.))
            yaw.append(np.degrees(np.arctan2(face.x(),-face.y())))
            self.assertEqual(pedals,(0.,0.))
            for hand in track.hands:
                self.assertEqual(hand.swing(t).phase,'покой')
        self.assertGreater(np.ptp(yaw),10.)

    def test_rest_and_silence(self):
        levels = np.zeros((rhythm.MIX_ROWS,200))
        levels[25:29,20:30] = 1.
        levels[1,25:] = 1.
        levels[20,25:] = 1.
        track = DrumTrack((np.arange(8)*.5,0,levels))
        self.assertFalse(any(lane.times for lane in track.hands+track.kicks))
        bones,pulses = track.pose(0.,0.,0.,0.)
        forward = bones[1].mapVector(V(0.,0.,1.))
        self.assertTrue(5. < np.degrees(np.arcsin(-forward.y())) < 10.)
        later,_ = track.pose(1.,0.,0.,0.)
        self.assertEqual(later[20], bones[20])
        self.assertNotEqual(later[2], bones[2])
        self.assertEqual(track.expression(2.34)[0],1.)
        self.assertEqual(track.expression(2.10)[0],0.)
        self.assertAlmostEqual(bones[20].map(V()).y(), SETBACK, places=5)
        self.assertEqual(pulses,(0.,0.))
