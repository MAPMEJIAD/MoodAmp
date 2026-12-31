import unittest

import numpy as np

from metal_girl.charlie_model import CABINET_FRONT, CABINET_LEFT, CABINET_WIDTH, TO_SCREEN, Model, weights
from metal_girl.performance import DeepMotion, Fretting, SHAPES, shape
from metal_girl.rhythm import RATE, features, guitar_activity
from metal_girl.stage import (
    ARMS, HIP, LEGS, SKULL, V, body_pose, deep_curve, floor_step, fold_clearance, head_windup, move,
    nod_pose, pose, quiet_passages, riff_curve, squat_depth, stance_root, turn,
)


def sample(bend,stroke=0.,name='Rest 3',position=None):
    fret = Fretting()
    fret.params = shape(name)
    if position is not None:
        fret.follow(position,0.)
    pelvis,lumbar,torso = body_pose(0.,0.,0.,0.,0.,hip=bend,spine=bend,
                                    shoulder=bend,tilt=fold_clearance(bend,0.)[0])
    neck,head = nod_pose(torso,0.)
    return pose(pelvis,lumbar,torso,neck,head,stroke,fret,bend,0.,0.)


def mesh_overlap(a,b):
    """Triangle separating-axis test with a bounding box prefilter."""
    def nearby(tris,other):
        low,high = other.min((0,1)),other.max((0,1))
        return tris[((tris.max(1)>=low)&(tris.min(1)<=high)).all(1)]

    a = nearby(a,b)
    if not len(a):
        return False
    b = nearby(b,a)
    low = np.maximum(a.min(1)[:,None],b.min(1))
    high = np.minimum(a.max(1)[:,None],b.max(1))
    i,j = np.nonzero((low<=high).all(2))
    if not len(i):
        return False
    a,b = a[i],b[j]
    ea,eb = a-np.roll(a,1,1),b-np.roll(b,1,1)
    axes = np.concatenate((np.cross(ea[:,0],ea[:,1])[:,None],
                           np.cross(eb[:,0],eb[:,1])[:,None],
                           np.cross(ea[:,:,None],eb[:,None]).reshape(-1,9,3)),axis=1)
    pa,pb = a@axes.transpose(0,2,1),b@axes.transpose(0,2,1)
    return ((pa.min(1)<=pb.max(1)) & (pb.min(1)<=pa.max(1))).all(1).any()


class MotionTest(unittest.TestCase):
    def test_head_trails_chest_and_catches_first_accent(self):
        for riff in (True, False):
            duration = 1. if riff else DeepMotion.down
            def tilt(u):
                if riff:
                    return 23*riff_curve(u,0.,16)+19*riff_curve(u,.065,16)
                return sum(weight*deep_curve(u*duration,delay,16)
                           for weight,delay in ((30,0.),(33,.12),(32,.24)))

            positions = np.linspace(0, 1, 201)
            offsets = [head_windup(u, tilt(u), riff) for u in positions]
            self.assertEqual((offsets[0], offsets[-1]), (0., 0.))
            self.assertLess(offsets[100], -7.)
            self.assertGreaterEqual(min(offsets), -15.)
            self.assertLess(abs(offsets[180]), .5)
            self.assertLess(np.max(np.abs(np.diff(offsets))), .6)

    def test_fold_clears_raised_leg_with_both_fret_extremes(self):
        # Check the deformed body triangles, not just joint distances.
        from metal_girl.charlie_model import smooth
        _,xyz,_,_,indices = next(m for m in Model().meshes() if m[0]==2)
        ids,w = weights(2,xyz,indices)
        ids = ids.astype(int)
        main = ids[:,0]
        tri = indices.reshape(-1,3)
        upper = ((main<=3)&(xyz[:,2]>1.105)) | np.isin(main,[24,25,16])
        leg = np.isin(main,[13,14])
        top,thigh = tri[upper[tri].all(1)],tri[leg[tri].all(1)]
        soft = (smooth(xyz[:,2],1.165,1.23)*(1-smooth(xyz[:,2],1.285,1.34))
                *(1-smooth(xyz[:,1],-.012,.063))*(main<=2))
        points = np.column_stack((xyz,np.ones(len(xyz))))
        for name,position in [('E5',None),('A5',None),('Rest 3',1.),('Rest 3',5.),('Rest 3',10.)]:
            for fold in np.linspace(.25,1.,16):
                joints = sample(float(fold),name=name,position=position)
                matrices = np.array([m.copyDataTo() for m in joints]).reshape(-1,4,4)
                skin = np.einsum('ni,nijk->njk',w,matrices[ids])
                # Include the maximum forward displacement of the top.
                points[:,1] = xyz[:,1]-.009*soft
                world = np.einsum('nij,nj->ni',skin,points)[:,:3]
                self.assertFalse(mesh_overlap(world[top],world[thigh]),(position,fold))

    def test_chest_spring_is_bounded_and_settles_without_a_seek_impulse(self):
        from metal_girl.performance import ChestSpring
        spring = ChestSpring()
        upright,folded = sample(0.)[2],sample(1.)[2]
        spring.update(upright,1/60)
        spring.update(folded,1/60,seek=True)
        target = spring.offset
        self.assertEqual(spring.velocity,(0.,0.))
        spring.update(move(0.,0.,.03)*folded,1/60)
        self.assertNotEqual(spring.offset,target)
        for _ in range(120):
            spring.update(folded,1/60)
            self.assertLessEqual(max(map(abs,spring.offset)),.009)
        np.testing.assert_allclose(spring.offset,target,atol=1e-7)

    def test_bent_nod_rotates_without_large_skull_travel(self):
        torso = sample(1.)[2]
        down = nod_pose(torso,2)[1]
        up = nod_pose(torso,-18)[1]
        skull = V(*SKULL)
        self.assertLess((up.map(skull)-down.map(skull)).length(),.01)
        forward = V(0,-1,0)
        self.assertGreater((up.mapVector(forward)-down.mapVector(forward)).length(),.3)

    def test_feet_stay_on_platform_and_amp(self):
        for bend in (0.,.25,.5,.75,1.):
            joints = sample(bend)
            for i,(a,b,c) in enumerate(LEGS):
                upper,lower,foot = joints[10+3*i:13+3*i]
                self.assertTrue(foot.isIdentity())
                self.assertLess((upper.map(a)-joints[0].map(a)).length(),1e-5)
                self.assertLess((upper.map(b)-lower.map(b)).length(),1e-5)
                self.assertLess((lower.map(c)-c).length(),1e-5)

    def test_fretting_follows_neck_in_both_stances_and_bows(self):
        for bend in (0.,.3,.5,1.):
            for step in (0.,1.):
                locations = []
                for position in np.linspace(1.,10.,19):
                    grip = Fretting()
                    grip.follow(float(position),.35)
                    body = turn(move(0.,0.,0.),HIP,80*bend)
                    joints = pose(body,body,body,body,body,1.,grip,bend,0.,0.,step)
                    a,b,c,_ = ARMS[1]
                    upper,lower = joints[24:26]
                    self.assertLess((upper.map(b)-lower.map(b)).length(),1e-5)
                    self.assertLess((lower.map(c)-joints[16].map(c)).length(),1e-5)
                    hand = joints[7].inverted()[0]*joints[16]
                    locations.append(hand.map(c)-c)
                axis = V(.911,-.155,.382).normalized()
                for before,after in zip(locations,locations[1:]):
                    self.assertGreater(V.dotProduct((before-after).normalized(),axis),.999)
                self.assertGreater((locations[0]-locations[-1]).length(),.19)

    def test_strap_allows_small_motion_in_bow_with_boot_on_amp(self):
        from metal_girl.stage import instrument_pose
        fret = Fretting()
        fret.follow(4.,0.)
        for step in (0.,1.):
            for fold in (0.,1.):
                tilt = fold_clearance(fold,step)[0]
                def torso(rock,sink):
                    return body_pose(step,0.,0.,0.,rock,0.,0.,fold,fold,fold,tilt,sink)[2]
                neutral = torso(0.,.014)
                guitars = [instrument_pose(body,0.,fret,fold,step,neutral)[0]
                           for body in (neutral,torso(-5.,.025))]
                if fold and not step:
                    a,b = guitars
                    axis = V(.911,-.155,.382)
                    drift = (a.map(ARMS[0][2])-b.map(ARMS[0][2])).length()
                    self.assertTrue(.001 < drift < .018,drift)
                    self.assertLess((a.mapVector(axis)-b.mapVector(axis)).length(),.02)
                else:
                    a,b = guitars
                    axis = V(.911,-.155,.382)
                    self.assertGreater((a.mapVector(axis)-b.mapVector(axis)).length(),.01)
                    self.assertGreater((a.map(ARMS[0][2])-b.map(ARMS[0][2])).length(),.005)

    def test_attack_clock_holds_chords_and_crosses_once_per_attack(self):
        from metal_girl.stage import attack_motion, pick_events
        ages = np.arange(100)/50.
        ages[20:] -= .39
        ages[27:] -= .14
        events = pick_events(ages,.02)
        np.testing.assert_allclose(events,[.02,.41,.55])
        def wrist(t):
            return attack_motion(events,t,1.,1.,3.)[1]
        for hit in events:
            self.assertAlmostEqual(wrist(hit),0.)
            self.assertLess(wrist(hit-.01)*wrist(hit+.01),0.)
        self.assertAlmostEqual(wrist(1.),wrist(1.8))
        self.assertEqual(attack_motion(events,.41,0.,1.,3.),(0.,0.,0.))

    def test_pitch_change_only_fills_a_gap_in_the_pick_clock(self):
        from metal_girl.stage import pick_events
        ages = np.arange(100)/50.
        frets = np.ones(100)
        frets[10:30] = 4.
        events = pick_events(ages,0.,frets)
        np.testing.assert_allclose(events,[0.,.48])

    def test_picking_lead_and_palm_mute(self):
        from metal_girl.stage import pick_motion, picking_density
        slow,fast = [picking_density((np.arange(200)%n)/50.)[100] for n in (50,10)]
        self.assertEqual(pick_motion(0.,2,0.,1.,fast),(0.,0.,0.))
        for density in (slow,fast):
            arm,wrist,mute = pick_motion(0.,1,1.,1.,density)
            self.assertGreater(arm,0.)
            self.assertEqual(wrist,0.)
            self.assertEqual(pick_motion(0.,1,1.,0.,density)[2],0.)
            self.assertEqual(mute,float(density==fast))
        wide = pick_motion(.25,1,1.,1.,slow)
        tight = pick_motion(.25,1,1.,1.,fast)
        self.assertLess(tight[0],wide[0]*.5)
        self.assertLess(tight[1],wide[1])

    def test_strum_crosses_strings_at_pickup_height(self):
        # Mesh vertex on the string-facing edge of the picking fingers.
        tip = V(.023846,-.161401,1.183862)
        for bend in (0.,1.):
            heights = []
            for stroke in (-1.,0.,1.):
                j = sample(bend,stroke)
                point = (j[7].inverted()[0]*j[9]).map(tip)
                # The two pickup centres on the GLB are at X=-.187 and -.123.
                self.assertTrue(-.187 < point.x() < -.123)
                heights.append(point.z()-(1.14+.37*(point.x()+.03)))
            self.assertLess(abs(heights[1]),.010)
            self.assertGreater(heights[0],.016)
            self.assertLess(heights[-1],-.016)

    def test_bow_keeps_neck_angle_and_elbow_down(self):
        a,b,c,_ = ARMS[1]
        for position in (1.,3.,5.,10.):
            upright = sample(0.,position=position)
            for bend in np.linspace(0.,1.,21):
                joints = sample(float(bend),position=position)
                for axis in (V(1,0,0),V(0,0,1)):
                    self.assertLess((joints[7].mapVector(axis)-upright[7].mapVector(axis)).length(),1e-5)
                elbow = joints[24].map(b)
                wrist = joints[16].map(c)
                shoulder = joints[2].map(a)
                self.assertLess(elbow.z(),wrist.z()-.03)
                self.assertLess((wrist-shoulder).length(),.95*((a-b).length()+(b-c).length()))

    def test_model_and_weights(self):
        model = Model()
        for kind,xyz,normals,uv,indices in model.meshes():
            ids,w = weights(kind,xyz,indices)
            self.assertLess(indices.max(),len(xyz))
            self.assertLess(ids.max(),30)
            self.assertTrue(np.all(w>=0))
            np.testing.assert_allclose(w.sum(axis=1),1.,atol=1e-6)
            if kind==9:
                self.assertEqual(set(ids[:,0]),{12,15})
            if kind==2:
                self.assertTrue(set(range(17,21)).issubset(set(ids[:,0])))
            if kind==0:
                self.assertEqual(ids[0,0],7)
                self.assertEqual(ids[-1,0],8)
            image,_ = model.material(kind)
            if image is not None:
                self.assertFalse(image.isNull())

    def test_rouge_hair_keeps_crown_fixed_and_strands_free(self):
        parts = [(k,v,idx) for k,v,_,_,idx in Model().meshes() if k in (3,17,18,19,20)]
        self.assertEqual([k for k,_,_ in parts],[17])
        kind,xyz,indices = parts[0]
        ids,w = weights(kind,xyz,indices)
        crown = xyz[:,2] > 1.61
        self.assertTrue(crown.any())
        self.assertTrue(np.all(ids[crown,0] == 4))
        np.testing.assert_allclose(w[crown,0],1.)
        strands = {5,6,26,27,28}
        self.assertEqual(set(ids[w>0]),strands | {4})

        body = sample(1.)[:5]
        still,lagged = [pose(*body,0.,Fretting(),1.,lag,0.) for lag in (0.,12.)]
        affected = {i for i,(a,b) in enumerate(zip(still,lagged))
                    if not np.allclose(a.copyDataTo(),b.copyDataTo())}
        self.assertEqual(affected,strands)

    def test_bow_preserves_both_grips_and_arm_lengths(self):
        for name in SHAPES:
            for stroke in (0.,1.,-1.):
                reference = None
                for bend in (0.,.25,.5,.75,1.):
                    joints = sample(bend,stroke,name)
                    relative = []
                    for i,(a,b,c,hand) in enumerate(ARMS):
                        upper,lower = joints[22+2*i:24+2*i]
                        self.assertLess((upper.map(a)-joints[2].map(a)).length(),1e-5)
                        self.assertLess((upper.map(b)-lower.map(b)).length(),1e-5)
                        self.assertLess((lower.map(c)-joints[hand].map(c)).length(),1e-5)
                        relative.append((joints[7].inverted()[0]*joints[hand]).copyDataTo())
                    if reference is None:
                        reference = relative
                    np.testing.assert_allclose(relative,reference,atol=1e-5)

    def test_long_quiet_passage_and_return_before_riff(self):
        beats = np.arange(129)*.5
        levels = np.zeros((20,3201))
        levels[13] = -1
        levels[4] = 3
        for start,end in ((0,3),(4,10),(11,16),(18,26)):
            levels[4,100*start:100*end] = 2
        # A three-bar break and a second break too soon after the first
        # do not cause repeated stepping. Position depends only on beat.
        plan = quiet_passages((beats,0,levels))
        self.assertEqual(plan,[(20,40),(76,104)])
        for beat,step in [(20,0.),(20.8,.5),(21.6,1.),(26,1.),
                          (38.4,1.),(39.2,.5),(40,0.),(0,0.)]:
            self.assertAlmostEqual(floor_step(beat,plan),step)
        levels[13,400:1000] = 16
        self.assertNotIn((20,40),quiet_passages((beats,0,levels)))

    def test_step_clears_cabinet_and_preserves_leg_lengths(self):
        meshes = {k:p for k,p,*_ in Model().meshes() if k in (9,21)}
        boots = meshes[9]
        cabinet = meshes[21] @ TO_SCREEN.T
        left,front,_ = cabinet.min(axis=0)
        right,back,_ = cabinet.max(axis=0)
        np.testing.assert_allclose([left,front,right-left],
                                   [CABINET_LEFT,CABINET_FRONT,CABINET_WIDTH],atol=.001)
        sole = boots[boots[:,0]>0]
        contact = sole[sole[:,2]<.55] @ TO_SCREEN.T
        self.assertTrue(np.all((contact[:,0]>left)&(contact[:,0]<right)))
        self.assertTrue(np.all((contact[:,1]>front)&(contact[:,1]<back)))
        ground = boots[boots[:,0]<0,2].min()
        for step in np.linspace(0.,1.,51):
            root,straighten = stance_root(float(step),0.,0.,0.)
            torso = turn(root,(-.045,.074,1.058),straighten)
            j = pose(root,torso,torso,torso,torso,0.,Fretting(),0.,0.,0.,float(step))
            for i,(a,b,c) in enumerate(LEGS):
                upper,lower,foot = j[10+3*i:13+3*i]
                self.assertLess((upper.map(b)-lower.map(b)).length(),1e-5)
                self.assertLess((foot.map(c)-lower.map(c)).length(),1e-5)
            m = np.array(j[15].copyDataTo()).reshape(4,4)
            x,y,z = ((sole@m[:3,:3].T+m[:3,3]) @ TO_SCREEN.T).T
            inside = (x>left)&(x<right)&(y>front)&(y<back)
            self.assertFalse(np.any((z<.543)&inside))
            self.assertGreaterEqual(z.min(),ground-.001)
        self.assertAlmostEqual(z.min(),ground,places=3)
        mid = (LEGS[0][2]+j[15].map(LEGS[1][2]))*.5
        self.assertLess(abs(root.map(V(*HIP)).x()-mid.x()),.02)
        self.assertLess(abs(torso.map(V(*SKULL)).x()-mid.x()),.04)

    def test_knees_follow_nod_and_settle_on_ascent(self):
        self.assertEqual(squat_depth(True,0.,0.,0.),0.)
        low = squat_depth(False,1.,1.,1.)
        self.assertAlmostEqual(squat_depth(True,1.,0.,0.),low)
        self.assertAlmostEqual(low,.028)
        self.assertEqual(squat_depth(False,1.,1.,-1.),0.)
        self.assertLess(squat_depth(False,.5,.5,1.),low*.5)
        self.assertEqual(squat_depth(False,0.,0.,1.),0.)

    def test_phrase_variation_is_smooth_and_seekable(self):
        from metal_girl.stage import variation, gestures
        self.assertEqual({variation(i)[0] for i in range(128)}, set(range(4)))
        for i in range(16, 145, 16):
            before = variation(i-.0001)[1]
            after = variation(i+.0001)[1]
            np.testing.assert_allclose(before,after,atol=1e-6)
            self.assertAlmostEqual(sum(after),1)
            self.assertEqual(variation(i),variation(i+128))
            # Deep owns the pose completely at full blend.
            self.assertFalse(any(gestures(i,1,after,1,0,0,0)))
        self.assertGreater(gestures(20,0,variation(20)[1],0,0,0,1)[4],10)

    def test_breakdown_requires_repeated_muted_guitar_and_drums(self):
        from metal_girl.rhythm import breakdowns
        from metal_girl.stage import gestures
        frames = np.arange(600)
        down = np.array([0,200,400,599])
        hits = frames[frames%100==20]
        guitar = np.zeros((4,600))
        guitar[0] = 1
        guitar[2] = ((frames-20)%100)/100
        details = np.zeros((9,600))
        details[1],details[2],details[4],details[8] = .8,2,.75,-1
        chord = (guitar[2]<.52).astype(float)
        def detect(signal=chord,kicks=hits):
            return breakdowns(down,signal,guitar,details,kicks)
        split,impact = detect()
        self.assertEqual(split[100],1.)
        self.assertEqual(impact[120],1.)
        self.assertEqual(impact[180],0.)
        high = gestures(0,1,[1,0,0,0],1,1,0,1)
        low = gestures(0,1,[1,0,0,0],0,1,0,1)
        self.assertEqual(high[2:4],low[2:4])
        self.assertGreater(high[4],low[4])
        self.assertGreater(high[-1],low[-1])
        self.assertFalse(detect(np.ones_like(chord))[0].any())
        self.assertFalse(detect(kicks=hits[:2])[0].any())
        self.assertFalse(detect(kicks=hits+24)[0].any())
        details[2] = 6.
        self.assertFalse(detect()[0].any())
        details[2],details[8] = 2.,0.
        self.assertFalse(detect()[0].any())
        details[8],guitar[0] = -1.,0.
        self.assertFalse(detect()[0].any())

    def test_fast_hits_and_double_nods_never_launch_a_torso_bow(self):
        from metal_girl.stage import gestures
        phases = np.arange(0.,8.,1/120)
        for split,weights in ((1.,[1,0,0,0]),(0.,[0,0,0,1])):
            poses = np.array([gestures(p,1.,weights,.5+.5*np.cos(4*np.pi*p),
                                       split,0.,1.) for p in phases])
            angle = 23*poses[:,2]+19*poses[:,3]
            self.assertLess(angle.max(),9.)
            self.assertGreater(np.ptp(poses[:,4]),10.)

    def test_repeated_riff_ignores_short_label_changes_and_respects_silence(self):
        from metal_girl.rhythm import held_riffs
        beats = np.arange(49)*.5
        levels = np.zeros((25,1201))
        levels[[0,1,6,9,14]] = .9
        levels[4] = 3
        levels[7] = 2.
        levels[10] = 4
        levels[13] = -1
        levels[18,::25] = 2.
        levels[24,12::25] = 3.
        levels[16] = np.arange(1201)%25/50
        levels[22,0:300] = levels[22,700:900] = 1.
        levels[4,400:600] = 2
        grid = (beats,0,levels)
        self.assertEqual(held_riffs(grid,[]),[(0,48)])
        self.assertEqual(held_riffs(grid,[(16,32)]),[])
        levels[20,550:580] = 1.
        self.assertEqual(held_riffs(grid,[]),[(0,16),(24,48)])
        levels[14] = 0.
        self.assertEqual(held_riffs(grid,[]),[])

    def test_riff_descends_once_and_holds_through_nods_and_seeks(self):
        from metal_girl.stage import riff_curve
        m = DeepMotion()
        transitions = []
        windows = [(8,64)]
        for beat in np.arange(0.,65.,.05):
            previous = m.state
            m.update(beat,windows,True,not 20<=beat<=28,False,{8})
            if m.state!=previous:
                transitions.append(m.state)
            if 9<=beat<41:
                self.assertEqual(m.state,'BENT_HEADBANG')
                self.assertEqual(riff_curve(beat-m.start,.065,m.rise-m.start),1.)
        self.assertEqual(transitions,['PREPARE','DESCEND','BENT_HEADBANG','ASCEND',
                                      'RECOVERY','NORMAL'])
        self.assertAlmostEqual(riff_curve(.5,0.,33.),.5)
        for beat,state in [(20,'BENT_HEADBANG'),(30,'BENT_HEADBANG'),
                           (44,'ASCEND'),(60,'NORMAL')]:
            m.update(beat,windows,True,True,True,{8})
            self.assertEqual(m.state,state)
        self.assertFalse(any(riff_curve(t,0.,33.) for t in (45,49,53)))

    def test_true_stop_and_restart_only_inside_music(self):
        from metal_girl.rhythm import musical_stops
        from metal_girl.stage import gestures
        rms = np.zeros(600)
        rms[60:540] = .12
        rms[120:136] = rms[280:350] = 0
        rms[410:475] = .022
        rest,restart = musical_stops(rms)
        self.assertEqual(rest[315],1)
        self.assertFalse(rest[:270].any() or rest[360:].any())
        self.assertTrue(350<=np.argmax(restart)<=370)
        self.assertFalse(restart[:330].any() or restart[400:].any())
        sway,roll,bend,chest,chin,sink = gestures(.5,1,[1,0,0,0],0,0,1,1)
        self.assertEqual((sway,roll,bend,chest,sink),(0,0,0,0,0))
        self.assertLess(chin,0)

    def test_consistent_drum_timing_rejects_offbeats_and_fills(self):
        m = DeepMotion()
        beats = np.arange(0,12,.5)
        m.transients = list(beats[1::2]+.04)
        m.plan_kicks(sorted([(b+.04,2.) for b in beats[::2]]+
                            [(b+.25,4.) for b in beats]))
        self.assertLess(abs(m.groove(3.04,beats,0)-6),.015)
        self.assertLess(abs(m.groove(3.54,beats,0)-7),.045)
        times = np.arange(.1,11,.01)
        self.assertTrue(np.all(np.diff([m.groove(t,beats,0) for t in times])>0))
        m.plan_kicks([(b+.25,4.) for b in beats])
        self.assertEqual(m.groove(3.5,beats,0),7.)

    def test_groove(self):
        m=DeepMotion()
        beats=np.arange(0,20,.7)
        m.plan_kicks([(1.5,2.),(2.4,2.),(3.3,2.)])
        self.assertAlmostEqual(m.groove(1.42,beats,0),2.)
        phase=[m.groove(t,beats,0) for t in np.arange(0,10,.01)]
        self.assertTrue(np.all(np.diff(phase)>0))
        self.assertLess(np.max(np.abs(np.array(phase)-np.arange(0,10,.01)/.7)),.061)

    def test_seek_includes_ascent_and_cooldown(self):
        motion = DeepMotion()
        windows = [(8,24),(36,52),(64,80)]
        for beat,expected in [(15,'BENT_HEADBANG'),(29,'ASCEND'),(38,'RECOVERY'),
                              (43,'NORMAL'),(64.5,'DESCEND')]:
            motion.update(beat,windows,True,True,True)
            self.assertEqual(motion.state,expected)
        motion.update(29,windows,False,False,True)
        self.assertAlmostEqual(motion.rise,24)
        self.assertEqual(motion.state,'ASCEND')

    def test_deep_waits_for_rhythm_change_only_after_a_build(self):
        from metal_girl.rhythm import deep_windows
        beats = np.arange(49)*.6
        levels = np.zeros((25,1500))
        levels[0] = .9
        levels[8] = .48
        levels[12] = 6
        levels[13] = -1
        levels[13,240:720] = 8
        levels[12,240:720] = 0
        grid = (beats,0,levels)
        # Uniformly accented riff. A volume drop alone is insufficient.
        levels[18,::15] = 2.
        levels[24,::15] = 3.
        levels[0,480:] = .67
        self.assertEqual(deep_windows(grid),([[8,24]],[]))
        # Two dense bars lead into a different pattern with longer gaps.
        levels[18:,480:] = 0.
        levels[18,480::60] = 2.
        levels[24,510::60] = 3.
        self.assertEqual(deep_windows(grid),([[16,32]],[(8,16)]))
        levels[0,480:] = .9
        levels[8,480:] = 1.1
        self.assertEqual(deep_windows(grid),([[16,32]],[(8,16)]))
        # Never stretch the shifted window into an ineligible quiet verse.
        levels[12,720:] = 1
        self.assertEqual(deep_windows(grid),([[8,24]],[]))

    def test_stances_do_not_depend_on_riff_type(self):
        from metal_girl.stage import stance_plan
        beats = np.arange(385)*.5
        levels = np.ones((25,9601))
        levels[4] = 3
        levels[13] = -1
        levels[20:] = 0
        windows = [(40,56),(100,116)]
        plan = stance_plan((beats,0,levels),windows)
        self.assertEqual(floor_step(42,plan),1.)
        self.assertEqual(floor_step(102,plan),0.)
        for start,stop in windows:
            steps = {floor_step(t,plan) for t in np.arange(start-3,stop+12,.1)}
            self.assertEqual(len(steps),1)
        self.assertTrue(all(b-a>=32 for a,b in plan))

    def test_lull_needs_a_sustained_return_and_ignores_pickup(self):
        from metal_girl.rhythm import MIX_ROWS, WINDOW, storm_drops
        delay = WINDOW/(2*RATE)
        for period in (.40,.60,.78):
            beats = np.arange(25)*period+delay
            levels = np.zeros((MIX_ROWS,round(beats[-1]*50)+1))
            j = round(8*period*50)
            levels[[0,6,9,14],j:] = .9
            levels[4,round(12*period*50):] = 3.
            levels[25,j-5] = .95
            levels[25,j::round(period*50)] = .8
            levels[27,j] = 1.
            grid = beats,0,levels
            self.assertEqual(storm_drops(grid),{8:j/50+delay})
            for row in (6,9,14,25):
                muted = levels.copy()
                muted[row] = 0.
                self.assertFalse(storm_drops((beats,0,muted)))
            fill = levels.copy()
            fill[0,j+18:] = .25
            self.assertFalse(storm_drops((beats,0,fill)))
            levels[0,:j] = .88
            self.assertFalse(storm_drops(grid))

    def test_charlie_and_roxy_wind_up_on_the_same_clock(self):
        from types import SimpleNamespace
        import threading
        from PySide6.QtWidgets import QApplication
        from metal_girl.stage import CharacterView
        from metal_girl.rhythm import MIX_ROWS, WINDOW
        app = QApplication.instance() or QApplication([])
        token = threading.Event()
        view = CharacterView(SimpleNamespace(analysis_cancel=token,signal_level=1.))
        view.timer.stop()
        self.addCleanup(view.close)
        delay = WINDOW/(2*RATE)
        beats = np.arange(25)*.5+delay
        levels = np.zeros((MIX_ROWS,601))
        levels[1] = 1.
        levels[13] = -1.
        levels[4,200:] = 3.
        levels[[0,14],200:] = 1.
        levels[25,200::25] = 1.
        view.set_grid(token,(beats,0,levels))
        view.set_audio_state('PLAY')
        poses = []
        for dt in (-.19, .04):
            t = beats[8]+dt
            view.render_position(t)
            roxy,_ = view.rendered_drums.pose(t,view.phase,view.drum_activity,view.heavy)
            poses.append([-m.mapVector(V(0,0,1)).y() for m in (view.joints[4],roxy[2])])
            if dt<0.:
                self.assertEqual(view.cue,'Общий замах')
                self.assertFalse(view.pick)
        self.assertTrue(np.all(np.subtract(poses[1],poses[0])>.4))

    def test_idle_moves_the_body_but_keeps_both_grips_and_feet_planted(self):
        from types import SimpleNamespace
        from PySide6.QtWidgets import QApplication
        from metal_girl.stage import CharacterView
        app = QApplication.instance() or QApplication([])
        view = CharacterView(SimpleNamespace())
        view.timer.stop()
        self.addCleanup(view.close)
        for step in (0.,1.):
            view.step = step
            hips, shoulders, gaze = [], [], []
            reference = None
            for t in np.arange(0.,13.,.08):
                view.render_idle(float(t))
                joints = view.joints
                hips.append(joints[0].map(V(*HIP)).x())
                shoulders.append(joints[2].map(ARMS[0][0]).x())
                gaze.append(view.expression[0])
                relative = [(joints[7].inverted()[0]*joints[i]).copyDataTo() for i in (9,16)]
                fixed = relative+[joints[i].copyDataTo() for i in (12,15)]
                if reference is None:
                    reference = fixed
                np.testing.assert_allclose(fixed,reference,atol=1e-5)
                for i,(a,b,c) in enumerate(LEGS):
                    ankle = joints[12+3*i].map(c)
                    self.assertLess((joints[0].map(a)-ankle).length(),(a-b).length()+(b-c).length())
            self.assertGreater(np.ptp(hips),.02)
            self.assertGreater(np.ptp(shoulders),.035)
            self.assertGreater(np.ptp(gaze),.007)
        view.set_audio_state('PAUSE')
        saved = [joint.copyDataTo() for joint in view.joints]
        view.animate()
        self.assertEqual(saved,[joint.copyDataTo() for joint in view.joints])

    def test_hand_prepares_before_confirmed_guitar_entry(self):
        from types import SimpleNamespace
        import threading
        from PySide6.QtWidgets import QApplication
        from metal_girl.stage import CharacterView
        app = QApplication.instance() or QApplication([])
        token = threading.Event()
        view = CharacterView(SimpleNamespace(analysis_cancel=token,signal_level=1.))
        view.timer.stop()
        self.addCleanup(view.close)
        levels = np.zeros((30,801))
        levels[:2] = 1.
        levels[13] = -1
        levels[14,100:] = 1.
        levels[16] = np.arange(801)/50.+1.
        levels[16,100:] -= 3.
        view.set_grid(token,(np.arange(33)*.5,0,levels))
        view.set_audio_state('PLAY')
        tip = V(.023846,-.161401,1.183862)
        def height(t):
            view.render_position(t)
            v = (view.joints[7].inverted()[0]*view.joints[9]).map(tip)
            return v.z()-1.14-.37*(v.x()+.03)
        at = view.pick_events[0]
        self.assertLess(abs(height(at-.2)),.002)
        self.assertGreater(height(at-.04),.003)
        self.assertLess(height(at+.04),-.003)

    def test_guitar_rests_while_drums_continue(self):
        from types import SimpleNamespace
        import threading
        from PySide6.QtWidgets import QApplication
        from metal_girl.stage import CharacterView
        app = QApplication.instance() or QApplication([])
        token = threading.Event()
        view = CharacterView(SimpleNamespace(analysis_cancel=token, signal_level=1.))
        view.timer.stop()
        self.addCleanup(view.close)
        view.set_audio_state('PLAY')
        view.render_position(.1)
        self.assertEqual(view.pick, 0.)  # No analysis yet, despite live audio.
        beats = np.arange(33)*.5
        levels = np.zeros((30,801))
        levels[:2] = 1.
        levels[13] = -1
        levels[14,50:150] = levels[14,250:] = 1.
        levels[25,::25] = 1.
        view.set_grid(token,(beats,0,levels))
        view.render_position(2.98)
        self.assertEqual(view.pick, 1.)
        view.render_position(3.02)
        self.assertTrue(0. < view.pick < 1.)
        hips = []
        for t in np.arange(3.04,4.6,.02):
            view.render_position(float(t))
            if t>3.4:
                hips.append(view.joints[0].map(V(*HIP)).x())
        self.assertEqual(view.pick, 0.)
        self.assertEqual(view.drum_activity, 1.)
        self.assertIn('Ожидание гитары', view.diagnostics)
        self.assertGreater(np.ptp(hips),.005)
        self.assertTrue(view.drum_track.kicks[0].times)
        # Seeking in either direction must restore the correct hand immediately.
        view.set_audio_state('PAUSE')
        view.on_seek(5.1+view.delay_ms/1000)
        self.assertEqual(view.pick, 1.)
        view.on_seek(4.98+view.delay_ms/1000)
        self.assertEqual(view.pick, 0.)
        view.set_audio_state('PLAY')
        view.render_position(5.02)
        self.assertTrue(0. < view.pick < 1.)

    def test_pause_freezes_every_joint_and_seek_previews_new_pose(self):
        from types import SimpleNamespace
        import threading
        from PySide6.QtWidgets import QApplication
        from metal_girl.stage import CharacterView
        app = QApplication.instance() or QApplication([])
        token = threading.Event()
        engine = SimpleNamespace(analysis_cancel=token,clock_anchor=True,
                                 audible_position=lambda: 6.32, signal_level=1.)
        view = CharacterView(engine)
        view.timer.stop()
        self.addCleanup(view.close)
        beats = np.arange(81)*.6
        levels = np.zeros((25,2401))
        levels[[0,1,6,14]] = 1.
        levels[4] = 3
        levels[13] = -1
        levels[13,240:720] = 8
        view.set_grid(token,(beats,0,levels))
        view.set_audio_state('PLAY')
        view.animate()
        self.assertEqual(view.motion.state,'BENT_HEADBANG')
        def snapshot():
            return (view.phase,view.step,view.hair,view.velocity,view.expression,
                    view.fret.name,view.chest_spring.offset,view.chest_spring.velocity,
                    [joint.copyDataTo() for joint in view.joints])
        saved = snapshot()
        view.set_audio_state('PAUSE')
        engine.audible_position = lambda: 7.
        for _ in range(5):
            view.animate()
        self.assertEqual(snapshot(),saved)
        view.set_audio_state('PLAY')
        engine.audible_position = lambda: 6.34
        view.animate()
        self.assertGreater(view.phase,saved[0])
        self.assertEqual(view.motion.state,'BENT_HEADBANG')
        view.set_audio_state('PAUSE')
        view.on_seek(16.2)
        self.assertEqual(view.motion.state,'ASCEND')
        changed = snapshot()
        self.assertNotEqual(changed,saved)
        view.animate()
        self.assertEqual(snapshot(),changed)
        view.on_seek(16.1)
        self.assertLess(view.phase,changed[0])
        view.set_audio_state('STOP')
        self.assertEqual(view.motion.state,'NORMAL')
        self.assertIsNone(view.last)

    def test_fast_and_full_folds_share_timeline_and_seek(self):
        from types import SimpleNamespace
        import threading
        from PySide6.QtWidgets import QApplication
        from metal_girl.stage import CharacterView
        app = QApplication.instance() or QApplication([])
        token = threading.Event()
        view = CharacterView(SimpleNamespace(analysis_cancel=token,signal_level=1.))
        view.timer.stop()
        self.addCleanup(view.close)
        beats = np.arange(81)*.5
        levels = np.zeros((25,2001))
        levels[13] = -1
        for a,b in ((0,500),(1100,1500)):
            levels[[0,1,6,9,14],a:b] = .9
            levels[4,a:b] = 3
            levels[7,a:b] = 2.
            levels[10,a:b] = 4
            levels[18,a:b:25] = 2.
        levels[13,1100:1500] = 44
        view.set_grid(token,(beats,0,levels))
        self.assertEqual(view.windows,[(0,20),(44,60)])
        view.set_audio_state('PAUSE')
        for beat,held in [(48,False),(7,True),(13,True),(53,False)]:
            view.on_seek(beats[beat])
            self.assertEqual(view.motion.state,'BENT_HEADBANG')
            self.assertEqual(view.motion.riff,held)
            self.assertEqual('Удержание' in view.diagnostics,held)

    def test_new_bow_waits_for_recovery_and_next_template_bar(self):
        m=DeepMotion()
        windows=[(8,24),(32,64)]
        for beat in np.arange(0.,45.,.05):
            m.update(beat,windows,True,True,False)
            if 24<=beat<36:
                self.assertEqual(m.state,'ASCEND')
        self.assertEqual(m.start,44)
        self.assertEqual(m.state,'DESCEND')
        m.update(44.5,windows,True,True,True)
        self.assertEqual(m.start,44)

    def test_timing(self):
        motion = DeepMotion()
        def state(beat, guitar=True):
            motion.update(beat, [(8,40)], guitar, guitar, False)
            return motion.state
        self.assertEqual(state(5), 'PREPARE')
        self.assertEqual(state(8), 'DESCEND')
        def angle(t):
            return sum(a*deep_curve(t,d,10) for a,d in ((30,0),(33,.12),(32,.24)))
        self.assertEqual(angle(0),0)
        self.assertTrue(42 <= angle(1) <= 49)
        self.assertAlmostEqual(angle(2),95)
        self.assertEqual(state(10),'BENT_HEADBANG')
        self.assertEqual(state(17,False),'BENT_HEADBANG')
        self.assertEqual(state(18,False),'ASCEND')
        self.assertEqual(state(29.99),'ASCEND')
        self.assertEqual(angle(22),0)
        self.assertEqual(state(30),'RECOVERY')
        self.assertEqual(state(33),'NORMAL')

    def test_cap_and_kicks(self):
        m = DeepMotion()
        m.maximum = 4
        for beat in range(5,27):
            m.update(beat,[(8,56)],True,True,False)
        self.assertEqual(m.state,'ASCEND')
        self.assertEqual(m.rise,26)
        grid = np.arange(0,20,.6)
        self.assertAlmostEqual(m.wave(.5,grid,0),-1)
        m.plan_kicks([(1,2),(1.2,3),(1.6,2),(2.3,.5)])
        self.assertEqual(m.kicks,[1,1.6])
        m.reset()
        self.assertAlmostEqual(m.wave(.6,grid,0),1)

    def test_irregular_kicks_keep_full_first_nod_and_steady_tempo(self):
        m = DeepMotion()
        beats = np.arange(0,30,.7)
        m.plan_kicks([(t,2) for t in (7.1,8.24,8.78,9.84,10.7,11.24,12.64)])
        self.assertAlmostEqual(m.wave(7.,beats,10),1.)
        self.assertAlmostEqual(m.wave(7.35,beats,10),-1.)
        m.wave(12.5,beats,10)
        periods = np.diff(m.cycles)
        self.assertTrue(np.all(np.abs(periods-.7)<=.04201))
        self.assertTrue(np.any(np.abs(periods-.7)>.001))
        self.assertAlmostEqual(m.wave(7.35,beats,10),-1.)
        m.reset()
        m.frequency = 1.25
        m.wave(12.5,beats,10)
        self.assertGreaterEqual(min(np.diff(m.cycles)),.8-1e-8)

    def test_synthetic_instruments(self):
        t = np.arange(3*RATE)/RATE
        drums = (np.sin(2*np.pi*60*t)+np.random.default_rng(42).normal(size=len(t)))*np.exp(-22*(t%.5))
        def tone(f):
            return sum(np.sin(2*np.pi*f*k*t)/k for k in range(1,11))
        voice, bass = tone(213),tone(55)
        for x in (drums,voice,bass,drums+voice+bass):
            presence = guitar_activity(features((.09*x).astype('f')))[0]
            self.assertLess(presence.mean(),.1)
        chord = sum(tone(f) for f in (110,164.81,220,277.18,329.63))
        present,stroke,*_ = guitar_activity(features((.09*chord).astype('f')))
        self.assertGreater(present.mean(),.95)
        self.assertLess(abs(stroke[50:]).max(),.001)

    def test_isolated_mute_is_not_a_pick(self):
        t = np.arange(5*RATE)/RATE
        x = .1*np.sin(2*np.pi*220*t)*(t>1)*(t<3)
        present,stroke,age,_ = guitar_activity(features(x.astype('f')),isolated=True)
        self.assertEqual(list(present[[50,200,400]]),[0,1,0])
        self.assertGreater(abs(stroke[90:130]).max(),.1)
        self.assertLess(abs(stroke[150:]).max(),.001)
        self.assertGreater(age[350],2)


if __name__ == '__main__':
    unittest.main()
