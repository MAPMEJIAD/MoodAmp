"""Seekable drum choreography. World axes match the Blender stage kit."""
from bisect import bisect_right
from typing import NamedTuple
from math import asin, cos, degrees, exp, pi, sin, sqrt, tanh, tau

import numpy as np
from PySide6.QtGui import QMatrix4x4 as Matrix, QQuaternion, QVector3D as V

from .audience import contact as eye_contact, sightline
from .drum_performance import Performance, smooth
from .rhythm import CYMBALS, FILL, KIT, MIX_ROWS, RATE, WINDOW

# Positive Y goes upstage. Seat and pelvis move together, the kit stays put.
SETBACK = .200
UP = V(0.,0.,1.)
# Bind shoulder, elbow, wrist, stick tip, back of hand and reachable contacts.
# Aim the tip marker slightly above the mesh to seat the rounded cap against
# each sloped surface. The two sticks approach the rack toms from behind the rim.
ARMS = (
    (V(-.219,1.52,1.383), V(-.463,1.439,1.164), V(-.401,1.114,1.396),
     V(-.236,.696,1.824), V(-.943,.054,.328), {
        'snare': V(-.06,.63,1.14515),
        'tom': V(-.29,.43,1.23869),
        'crash': V(-.80852,.753,1.6943),
     }),
    (V(.219,1.52,1.383), V(.445,1.445,1.144), V(.314,1.086,1.274),
     V(-.061,.610,1.385), V(-.096,.370,.924), {
        'snare': V(.08,.63,1.17970),
        'tom': V(.34,.435,1.23459),
        'hat': V(.795,.605,1.39392),
        'ride': V(.85,.84,1.58135),
     }),
)


def rotate(center, pitch, yaw=0., roll=0.):
    m = Matrix()
    m.translate(center)
    m.rotate(yaw, 0., 0., 1.)
    m.rotate(pitch, 1., 0., 0.)
    m.rotate(roll, 0., 1., 0.)
    m.translate(-center)
    return m


def segment(origin, dest, before, after, roll=0.):
    m = Matrix()
    m.translate(dest)
    if roll:
        m.rotate(roll, after.normalized())
    m.rotate(QQuaternion.rotationTo(before, after))
    m.translate(-origin)
    return m


# The grip is off the stick centreline. Use the actual shaft axes of
# Stick.R / Stick.L in the bind pose, not the wrist-to-tip directions.
SHAFT = (V(.217993,-.644070,.733249).normalized(),
         V(-.661439,-.717335,.218927).normalized())


# Turn the palms inward in mirrored directions. The shafts are offset from
# the wrists, so use the rolled wrist-to-tip vectors in both IK and posing.
GRIP_ROLL = tuple(QQuaternion.fromAxisAndAngle(axis, angle)
                  for axis,angle in zip(SHAFT,(90.,-90.)))
CONTACT_ANGLES = ({'snare':-10.,'tom':-6.,'crash':16.},
                  {'snare':-6.,'tom':-5.,'hat':-2.5,'ride':15.})
# Thumb/index pivot and little-finger clearance in the fitted fists.
REACH = .48
BUTT_TO_GRIP = .05
# Slide the rigid sticks towards their tips; retain the bind-space wrist.
STICK_SLIDE = .012
ARMS = tuple((*arm[:3],arm[3]+STICK_SLIDE*shaft,*arm[4:])
             for arm,shaft in zip(ARMS,SHAFT))
FULCRUM = tuple(arm[3]-REACH*shaft for arm,shaft in zip(ARMS,SHAFT))
BIND = tuple(QQuaternion.fromDirection(axis,arm[4]).conjugated()*roll
             for axis,arm,roll in zip(SHAFT,ARMS,GRIP_ROLL))


def contact(side, shoulder, name):
    """Aim the stick first, then solve the two fixed arm lengths to the wrist."""
    _,_,c,d,_,targets = ARMS[side]
    delta = targets[name]-shoulder
    direction = V(delta.x(),delta.y(),0.).normalized()
    hinge = V.crossProduct(direction,UP).normalized()
    shaft = QQuaternion.fromAxisAndAngle(hinge,CONTACT_ANGLES[side][name]).rotatedVector(direction)
    normal = V(.58 if side else -.58,0.,1.)
    grip = QQuaternion.fromDirection(shaft,normal)*BIND[side]
    to_wrist = delta-grip.rotatedVector(d-c)
    flare = {'crash':.12, 'hat':-.17}.get(name,.21)
    u,v = solve_links(side,to_wrist,V(flare if side else -flare,0.,-1.))
    return u,v,grip


def solve_links(side,to_wrist,pole):
    a,b,c = ARMS[side][:3]
    axis = to_wrist.normalized()
    upper,fore = (b-a).length(),(c-b).length()
    length = min(to_wrist.length(),upper+fore-.00001)
    along = (upper**2-fore**2+length**2)/(2.*length)
    down = (pole-axis*V.dotProduct(axis,pole)).normalized()
    u = axis*along+down*sqrt(max(0.,upper**2-along**2))
    return u,axis*length-u


def swing_link(u,v,f):
    return QQuaternion.slerp(QQuaternion(),QQuaternion.rotationTo(u,v),f).rotatedVector(u)


def cymbal_arc(side, shoulder, phase, accent):
    """Aim the rounded tip at the same player-facing rim as a short hit."""
    upper,fore,grip = contact(side,shoulder,'ride' if side else 'crash')
    axis = V.crossProduct(grip.rotatedVector(SHAFT[side]),UP).normalized()
    def pitch(v,angle):
        return QQuaternion.fromAxisAndAngle(axis,angle).rotatedVector(v)

    # Elbow starts down first. The wrist stays cocked through the first
    # part of the downswing, snaps at contact and trails the recovery.
    # Absorb the hit in a short dip, then let the stick rebound.
    if phase>0.:
        u = curve(((0.,0.,-13.),(.48,-3.,0.),(1.,-1.,0.)),phase)
        v = curve(((0.,0.,-18.),(.36,-4.,0.),(.88,-1.,0.),(1.,-.8,0.)),phase)
        arc = curve(((0.,0.,64.),(.34,12.,0.),(.76,7.,0.),(1.,8.,0.)),phase)
        return pitch(upper,u),pitch(fore,v),QQuaternion.fromAxisAndAngle(axis,arc)*grip
    u = curve(((-1.,12.,0.),(-.50,17.,0.),(-.32,19.,0.),
               (-.13,9.,-95.),(0.,0.,-45.)),phase)
    v = curve(((-1.,8.,0.),(-.44,15.,0.),(-.24,13.,-24.),
               (0.,0.,-112.)),phase)
    arc = curve(((-1.,95.,0.),(-.40,119.,0.),(-.20,102.,-160.),
                 (-.10,77.,-405.),(-.046,43.,-850.),(0.,0.,-930.)),phase)
    if accent and phase<0.:
        # Keep the build accent small and let the stick carry most of it.
        lead = smooth((-phase-.29)/.20)
        u += 6.*lead
        arc -= 18.*lead
    return pitch(upper,u),pitch(fore,v),QQuaternion.fromAxisAndAngle(axis,arc)*grip


def arm(side, torso, stroke, effort=0., crash=None):
    """FK around the contact solution, with the stick pivoting inside the grip."""
    a,b,c,_,_,_ = ARMS[side]
    shoulder = torso.map(a)
    start,end,f = stroke.start,stroke.end,stroke.blend
    upper,fore,grip = contact(side,shoulder,start)
    if start!=end:
        u,v,q = contact(side,shoulder,end)
        upper = swing_link(upper,u,f)
        fore = swing_link(fore,v,f)
        grip = QQuaternion.slerp(grip,q,f)
    shaft = grip.rotatedVector(SHAFT[side])
    axis = V.crossProduct(shaft,UP).normalized()
    # Limit shoulder travel on distant toms. High cymbals need less lift.
    margin = smooth((-upper.z()-.15)/.14)
    upper = QQuaternion.fromAxisAndAngle(axis,stroke.shoulder*margin).rotatedVector(upper)
    fore_pitch = degrees(asin(fore.normalized().z()))
    rise = stroke.forearm*min(1.,max(.18,(55.-fore_pitch)/26.))
    fore = QQuaternion.fromAxisAndAngle(axis,rise).rotatedVector(fore)
    # The upper arm leads the high backswing; keep the raised stick on
    # the outside of the temple. Both rotations preserve the bind lengths.
    sign = 1. if side else -1.
    lift = effort*smooth(stroke.forearm/21.)
    elbow_lift = effort*smooth(stroke.shoulder/8.)
    if effort:
        spread = (1.-f)*(start=='crash')+f*(end=='crash')
        u = V(sign*(.37+.35*spread),-.79,-.49).normalized()
        v = V(sign*(.02+.32*spread),-.35,.94).normalized()
        upper = swing_link(upper,u,.72*elbow_lift+.28*lift)
        fore = swing_link(fore,v,lift)
    elbow = shoulder+upper
    pitch = degrees(asin(shaft.z()))
    angle = stroke.arc*(75.-pitch)
    if effort:
        angle += effort*smooth((stroke.arc-READY)/.53)*12.
    if side and start!=end and 0.<f<1.:
        angle = clear_heads(elbow+fore,grip,axis,angle,stroke.finger,f)
    if crash:
        phase,weight,accent = crash
        lead,extension,rotation = cymbal_arc(side,shoulder,phase,accent)
        upper = swing_link(upper,lead,weight)
        fore = swing_link(fore,extension,weight)
        elbow = shoulder+upper
    hand = Matrix()
    hand.translate(elbow+fore)
    wrist = QQuaternion.fromAxisAndAngle(axis,angle-stroke.finger)*grip
    if effort:
        wrist = QQuaternion.fromAxisAndAngle(V(0,1,0),sign*7.*effort*smooth((stroke.arc-READY)/.48))*wrist
    finger = stroke.finger
    if crash:
        # Let the stick trail the palm at the fulcrum, settling exactly
        # on the impact frame. Keep the rounded butt inside the grip.
        lag = curve(((-1.,0.,0.),(-.36,0.,0.),(-.105,13.,0.),
                     (0.,0.,-120.),(.12,-3.,0.),(1.,0.,0.)),phase)
        finger += weight*(lag-finger)
        rotation = QQuaternion.fromAxisAndAngle(axis,-lag)*rotation
        wrist = QQuaternion.slerp(wrist,rotation,weight)
        # Open the wrist away from the face on the backswing.
        # Release the rotation before contact to preserve the rim target.
        if phase<0.:
            outward = sign*12.*weight*smooth(-phase/.26)
            wrist = QQuaternion.fromAxisAndAngle(V(0,1,0),outward)*wrist
        # Draw the tip around the lip rather than back through the plate.
        if phase>0.:
            sweep_out = smooth(phase)*smooth(weight/.46)
            wrist = QQuaternion.fromAxisAndAngle(UP,sign*8.*sweep_out)*wrist
    hand.rotate(wrist)
    hand.translate(-c)
    pivot = hand.map(FULCRUM[side])
    stick = Matrix()
    stick.translate(pivot)
    stick.rotate(QQuaternion.fromAxisAndAngle(axis,finger))
    stick.translate(-pivot)
    return (segment(a,shoulder,b-a,upper),
            segment(b,elbow,c-b,fore,-70. if side else 26.),hand,stick*hand)


# Plane centre, normal, rim radius and rounded cap offset, in stage space.
LEFT_HEADS = (
    (V(.005,.763,1.11854),V(-.230209,.273804,1.).normalized(),.30,.0067),
    (V(.2912,.2854,1.3152),V(0.,.575257,1.).normalized(),.21,.0044),
)


def clear_heads(wrist,grip,axis,angle,finger,blend):
    """Raise the left tip over the sloped snare and rack tom between instruments."""
    offset = grip.rotatedVector(FULCRUM[1]-ARMS[1][2])
    reach = QQuaternion.fromAxisAndAngle(axis,-finger).rotatedVector(offset)
    reach += grip.rotatedVector(REACH*SHAFT[1])
    # Let the extra clearance fade out continuously at both contact poses.
    rim = .014*smooth(blend*(1.-blend)/.08)
    for center,normal,radius,cap in LEFT_HEADS:
        for _ in range(2):
            delta = QQuaternion.fromAxisAndAngle(axis,angle).rotatedVector(reach)
            tip = wrist+delta-center
            height = V.dotProduct(tip,normal)
            distance = (tip-normal*height).length()-radius
            if height>=cap+rim or distance>=.09:
                break
            slope = V.dotProduct(V.crossProduct(axis,delta),normal)
            angle += degrees((cap+rim-height)/max(.25,slope))*smooth((.09-distance)/.065)
    return angle


def joint_points(joints, side):
    """Elbow, wrist and actual tip in stage coordinates for the side view."""
    _,b,c,tip,_,_ = ARMS[side]
    return (joints[4+3*side].map(b), joints[5+3*side].map(c), joints[21+side].map(tip))


def drop_windows(grid, builds):
    """Last bar of a build and its landing, on the local four-beat grid."""
    beats,offset,levels = grid
    entrances = {end for _,end in builds}
    frames = np.rint((beats-WINDOW/(2*RATE))*50).astype(int).clip(0,levels.shape[1])
    for i in range(offset+4,len(beats)-3,4):
        a,b,c = frames[i-4],frames[i],frames[i+3]
        if a >= b or b >= c:
            continue
        before,after = levels[:,a:b],levels[:,b:c]
        # A breakdown label fades in slightly before the downbeat.
        breakdown = before[22,0]<.5 and after[22].mean()>.5
        previous = before[4,(b-a)//2]
        heavy = previous<3 and np.mean(after[4]>=3)>.8
        rise = after[0].mean()-before[0].mean()
        restart = after[21,:15].max()>.5
        if not (i-offset in entrances or breakdown or
                (heavy and (rise>.10 or restart or previous==1))):
            continue
        # Require a percussive entrance, not just a change in guitar level.
        if levels[KIT,max(0,b-5):b+6].any() and after[1].mean()>.5:
            yield beats[i-4],beats[i]


class Stroke(NamedTuple):
    start: str
    end: str
    blend: float
    arc: float       # fraction from the target's contact angle to 75 degrees
    forearm: float   # joint rotations relative to the contact pose
    shoulder: float
    finger: float
    phase: str


def curve(points,t):
    # Cubic Hermite with separate incoming and outgoing slopes at impact.
    for (a,y,dy),(b,z,dz) in zip(points,points[1:]):
        if t <= b:
            u = max(0.,(t-a)/(b-a))
            return y+(z-y)*smooth(u)+(b-a)*u*(1-u)*(dy*(1-u)-dz*u)
    return points[-1][1]

RAISE = ((0,20,0),(.20,50,175),(.40,75,0),(.50,65,-180),(.60,30,-550),(.65,-10,-1060))
BOUNCE = ((.65,-10,475),(.72,15,243),(.85,30,0),(1.,20,0))
FORE = ((0,-3,0),(.2,19,80),(.34,26,0),(.45,22,-68),(.56,10,-145),(.65,0,-53))
RECOVER = ((.65,0,0),(.69,.2,16),(.84,7,0),(1.,-3,0))
LEAD = ((0,0,0),(.28,11,0),(.55,4,-43),(.65,0,0),(.86,1,0),(1,0,0))
ROLL = ((0,0,0),(.34,-2,0),(.53,2,0),(.65,0,-48))
RELEASE = ((.65,0,108),(.71,3,0),(.85,0,0),(1,0,0))
READY = 30./85.


def isolated(start,end,f,t,force):
    # The hand reverses before the shaft. At impact the tip velocity changes
    # sign immediately, while the forearm absorbs the impulse.
    down = t <= .65
    angle = curve(RAISE if down else BOUNCE,t)
    if down:
        phase = 'замах' if t<.4 else 'разгон'
        rest = READY*(1.-smooth(t/.65))
    else:
        phase = 'отскок' if t<.85 else 'возврат'
        rest = READY*smooth((t-.65)/.35)
    if abs(t-.65)<1.e-7:
        phase = 'контакт'
    arc = rest+((angle+10.)/85.-rest)*force
    fore = curve(FORE if down else RECOVER,t)
    return Stroke(start,end,f,arc,fore*force**1.5-3.*rest/READY*(1.-force**1.5),
                  curve(LEAD,t)*force**2,curve(ROLL if down else RELEASE,t)*force,phase)


# For rapid strokes, the rebound becomes the next backswing. Never stop in
# the ready pose between two closely spaced attacks.
FAST = ((0,0,4.),(.18,.51,1.8),(.61,1.,0),(.82,.77,-2.5),(1.,0,-6.5))
FAST_ARM = ((0,0,0),(.12,.10,1.6),(.50,1.,0),(.80,.43,-3.),(1.,0,-.8))
FAST_LEAD = ((0,0,0),(.42,1.,0),(1.,0,0))
FAST_GRIP = ((0,0,26),(.14,2.,0),(.50,-2.,0),(.83,2.,0),(1.,0,-28))


# A rolling accent uses the rebound to cock the wrist while the elbow
# has already started down. The last flick is short, with no dwell at impact.
FLICK = ((0,0,6.),(.18,.62,1.7),(.56,1.,0),(.78,.93,-.7),(.92,.62,-5.),(1.,0,-9.))
FLICK_ARM = ((0,0,0),(.16,.29,2.7),(.41,1.,0),(.67,.68,-2.),(.90,.09,-1.7),(1.,0,-.4))
FLICK_LEAD = ((0,0,0),(.32,1.,0),(.76,.12,-1.),(1.,0,0))


FLICK_GRIP = ((0,0,30),(.16,3.,0),(.45,-3.,0),(.79,5.,0),(1.,0,-48))


def roll_stroke(u, gap, force, start='snare', end='snare'):
    # The gap is between strikes of the SAME hand. Rapid rolls are powered
    # mostly by the wrist, with a larger forearm arc for spaced accents.
    room = smooth((gap-.12)/.30)
    lift = (.50+.50*room)*(.8+.2*force)
    phase = 'контакт' if u==0 else 'отскок' if u<.18 else 'замах' if u<.56 else 'сброс'
    return Stroke(start,end,smooth(u),lift*curve(FLICK,u),
                  (5.+21.*room)*curve(FLICK_ARM,u), (1.+8.*room)*curve(FLICK_LEAD,u),
                  lift*curve(FLICK_GRIP,u),'дробь · '+phase)


class Lane:
    """Ordered events with independent attack, rebound and decay."""
    def __init__(self):
        self.times = []
        self.events = []
        self.windups = {}
        self.rolls = set()
        self.open_hats = set()

    def add(self, t, strength, name=''):
        self.times.append(t)
        self.events.append((name,strength))

    def age(self, t):
        idx = bisect_right(self.times,t)-1
        if idx < 0:
            return 10., 0.
        return t-self.times[idx], self.events[idx][1]

    def vibration(self, t, rate):
        age, power = self.age(t)
        # Settle back to the contact plane just before the next strike.
        i = bisect_right(self.times,t)
        settle = smooth((self.times[i]-t)/.072) if i<len(self.times) else 1.
        return power*sin(tau*rate*age)*exp(-6*age)*settle

    def pedal(self,t):
        i = bisect_right(self.times,t)
        age,power = self.age(t)
        press = smooth(1.-age/(.095+.05*power))
        if i<len(self.times):
            press = max(press,smooth(1.-(self.times[i]-t)/.066))
        return press

    def pressure(self,t):
        age,power = self.age(t)
        i = bisect_right(self.times,t)
        squeeze = power*smooth(1.-age/.08)
        if i<len(self.times):
            squeeze += self.events[i][1]*smooth(1.-(self.times[i]-t)/.095)
        return .073*smooth(1.-abs(age-.11)/.09)-.065*min(squeeze,1.)

    def plan_windups(self, windows):
        """Reserve space for the landing first, then accent the preceding fill."""
        for start,end in windows:
            beat = (end-start)/4
            last = float('inf')
            for i in range(bisect_right(self.times,end+.11)-1,-1,-1):
                t = self.times[i]
                if t < start-.07:
                    break
                name,strength = self.events[i]
                if name == 'hat' or last-t < .72*beat:
                    continue
                gap = t-self.times[i-1] if i else float('inf')
                # A roll leaves too little time to lift an entire arm.
                room = smooth((gap-.16)/.19)
                if room < .22:
                    continue
                progress = smooth((t-start)/(end-start))
                power = room*(.67+.33*progress)*(.85+.15*strength)
                self.windups[i] = power
                last = t

    def focus(self, t, side):
        # Look towards an upcoming outside stroke before the shoulders follow.
        target = 0.
        for i in range(bisect_right(self.times,t-.40),bisect_right(self.times,t+.32)):
            name,strength = self.events[i]
            direction = {'hat':.26,'crash':-1.,'ride':1.,'tom':.52 if side else -.52}.get(name,0.)
            dt = self.times[i]-t
            target += direction*(.55+.45*strength)*smooth(1.-abs(dt)/(.32 if dt>0 else .40))
        return target

    def force(self, i):
        strength = self.events[i][1]
        if i in self.rolls:
            return .84+.16*strength
        name = self.events[i][0]
        if name=='hat':
            return (.28 if i in self.open_hats else .16)+.19*strength
        if name=='ride':
            return .29+.24*strength
        return min(1.,.26+.54*strength+.37*self.windups.get(i,0.))

    def central_run(self,t,stroke):
        """Blend the compact stroke in and out at the ends of a drum run."""
        drums = ('snare','tom')
        if stroke.start not in drums or stroke.end not in drums:
            return 0.
        i = bisect_right(self.times,t)
        amount = 0.
        for hit in (i-1,i):
            if not 0<=hit<len(self.times) or self.events[hit][0] not in drums:
                continue
            if hit in self.rolls or any(
                0<=other<len(self.times) and self.events[other][0] in drums
                and abs(self.times[hit]-self.times[other])<=.56
                for other in (hit-1,hit+1)
            ):
                age = t-self.times[hit]
                amount = max(amount,smooth((age+.65)/.18)*smooth((.40-age)/.10))
        return amount

    def effort(self,t,level,stroke):
        """High strokes only when there is time to raise a whole arm."""
        i = bisect_right(self.times,t)
        prev = self.times[i-1] if i else -100.
        nxt = self.times[i] if i<len(self.times) else float('inf')
        if not self.times:
            return 0.
        amount = smooth((level-1.34)/1.61)
        if i in self.rolls or i-1 in self.rolls:
            amount = max(.96,amount)
        elif i in self.windups and level>0.:
            amount = max(amount,.93*self.windups[i])
        if not amount:
            return 0.
        # An alternating roll has twice the inter-onset interval per arm.
        space = smooth((nxt-prev-.17)/.19)
        scales = {'snare':1.,'tom':1.04,'hat':0.,'ride':.12,'crash':1.08}
        scale = (1.-stroke.blend)*scales[stroke.start]+stroke.blend*scales[stroke.end]
        variation = .97+.03*sin((nxt if i<len(self.times) else prev)*15.27)
        return min(1.,amount*scale*space*variation)

    def crash_nod(self,t):
        """World pitch and blend for the screen-left crash, in audio time."""
        i = bisect_right(self.times,t)
        for hit in (i-1,i):
            if not 0<=hit<len(self.times) or self.events[hit][0]!='crash':
                continue
            dt = t-self.times[hit]
            if not -.40<dt<.34:
                continue
            prev = self.times[hit]-self.times[hit-1] if hit else float('inf')
            nxt = self.times[hit+1]-self.times[hit] if hit+1<len(self.times) else float('inf')
            attack = min(.40,.58*prev)
            release = min(.34,.42*nxt)
            strength = smooth((min(prev,nxt)-.16)/.30)
            if dt<0. and dt>-attack:
                u = 1.+dt/attack
                return -12.+70.*smooth((u-.56)/.44),strength*smooth(u/.56)
            if 0.<=dt<release:
                return 58.,strength*(1.-smooth(dt/release))
        return 0.,0.

    def crash_sweep(self,t):
        i = bisect_right(self.times,t)
        for hit in (i-1,i):
            if not 0<=hit<len(self.times) or self.events[hit][0] not in ('crash','ride'):
                continue
            before = self.times[hit]-self.times[hit-1] if hit else float('inf')
            after = self.times[hit+1]-self.times[hit] if hit+1<len(self.times) else float('inf')
            dt = t-self.times[hit]
            if before<.46 or after<.26:
                continue
            wind = min(.56,.64*before)
            release = min(.42,.36*after)
            if -wind<dt<release:
                if dt<0.:
                    weight = smooth((1.+dt/wind)/.52)
                    if hit not in self.windups:
                        weight *= 1.-.55*smooth((.96-before)/.50)*smooth(-dt/wind/.48)
                    return dt/wind,weight,hit in self.windups
                return min(1.,dt/(.31*release)),smooth((1.-dt/release)/.69),False
        return None

    def swing(self, t):
        i = bisect_right(self.times,t)
        prev = self.times[i-1] if i else -100.
        nxt = self.times[i] if i<len(self.times) else float('inf')
        gap = nxt-prev
        if i in self.rolls and i-1 in self.rolls and gap<.86:
            return roll_stroke((t-prev)/gap, gap, self.events[i][1],
                               self.events[i-1][0], self.events[i][0])
        release = .35 if i else 0.
        force = self.force(i) if i<len(self.times) else 0.
        wind = .20+.45*force
        if i and i<len(self.times) and (gap < release+wind or
                                      (gap<1. and self.events[i-1][0]==self.events[i][0])):
            start,end = self.events[i-1][0],self.events[i][0]
            u = (t-prev)/gap
            f = smooth(u)
            room = min(1.,gap/(.34 if i in self.rolls else .49))
            rebound = self.force(i-1)
            height = room*(rebound+(force-rebound)*smooth(u/.52))
            phase = 'контакт' if u==0. else 'отскок' if u<.18 else 'замах' if u<.61 else 'разгон'
            return Stroke(start,end,f,height*curve(FAST,u),
                          26.*height**1.5*curve(FAST_ARM,u),11.*height**2*curve(FAST_LEAD,u),
                          height*curve(FAST_GRIP,u),phase)
        ready = 'snare'
        if t-prev < release:
            u = (t-prev)/release
            return isolated(self.events[i-1][0],ready,smooth(u),.65+.35*u,self.force(i-1))
        if nxt-t < wind:
            u = 1.-(nxt-t)/wind
            return isolated(ready,self.events[i][0],smooth(u),.65*u,force)
        return Stroke(ready,ready,0.,READY,-3.,0.,0.,'покой')


def playable_columns(cues, rolls, drum_rms=None):
    """Keep ghost notes in a groove, skip faint isolated effects in long rests."""
    hits = np.flatnonzero(np.maximum(cues.max(axis=0),rolls))
    if drum_rms is None or not len(hits):
        return hits
    gaps = np.diff(hits, prepend=-10000, append=len(rolls)+10000)
    isolated = np.minimum(gaps[:-1], gaps[1:]) > 60  # 1.2 s on both sides
    isolated &= (cues[:,hits]>0).sum(axis=0)==1
    isolated &= (cues[:,hits].max(axis=0)<.55) & (rolls[hits]==0)
    if not isolated.any():
        return hits
    quiet = .25*np.percentile(drum_rms,95)
    keep = np.ones(len(hits), bool)
    for i in np.flatnonzero(isolated):
        j = hits[i]
        keep[i] = drum_rms[max(0,j-2):j+5].max() >= quiet
    return hits[keep]


class DrumTrack:
    def __init__(self, grid=None, builds=(), riff_starts=(), drops=()):
        self.hands = Lane(), Lane()
        self.kicks = Lane(), Lane()
        self.metal = {name:Lane() for name in ('crash','ride','hat')}
        if grid is None or len(grid[2]) < KIT.stop:
            self.performance = Performance(None,self.hands,self.kicks)
            return
        beats,offset,levels = grid
        cues = levels[KIT]
        cymbals = levels[CYMBALS] if len(levels)>=CYMBALS.stop else None
        # Reserve both hands for the fill. Keep the pedal lane and the
        # landing after the fill, even if a hat was detected on every snare.
        rolls = levels[FILL] if len(levels)>FILL else np.zeros_like(cues[0])
        hits = np.flatnonzero(rolls)
        reserved = np.zeros(len(rolls),dtype=bool)
        split_gap = 11 if cymbals is not None else 30
        for group in np.split(hits,np.flatnonzero(np.diff(hits)>split_gap)+1):
            if len(group):
                # In neural mode allow the landing crash immediately after
                # a roll. The two hands still need room for the first stroke.
                stop = group[-1]+(1 if cymbals is not None else 6)
                reserved[max(0,group[0]-13):stop] = True
        last_roll = -100.
        lead = 0
        # Single-frame timing jitter should not turn a snare into a tom fill.
        last = [-100.,-100.]
        last_kick = -100.
        last_crash = -100.
        foot = 0
        drum_rms = levels[MIX_ROWS+1] if cymbals is not None else None
        for j in playable_columns(cues, rolls, drum_rms):
            if levels[1,j] < .05 or levels[20,j] > .8:
                continue
            t = j/50+WINDOW/(2*RATE)
            kick,snare,metal,tom = map(float,cues[:,j])
            beat = int(np.searchsorted(beats,t-.075))
            downbeat = beat<len(beats) and abs(beats[beat]-t)<.075 and (beat-offset)%4==0
            if kick:
                foot = 1-foot if t-last_kick < .22 else 0
                self.kicks[foot].add(t,kick)
                last_kick = t
            if reserved[j]:
                if rolls[j]:
                    if t-last_roll>.60:
                        lead = int(last[1]<last[0])
                    hand = self.hands[lead]
                    hand.rolls.add(len(hand.times))
                    name = 'tom' if cymbals is not None and tom>snare else 'snare'
                    hand.add(t,float(rolls[j]),name)
                    last[lead] = last_roll = t
                    lead = 1-lead
                continue
            if cymbals is not None:
                self._play_kit(t, j, snare, tom, cymbals, last)
                continue
            crash = metal and (downbeat or (metal>.84 and kick)) and t-last_crash>.85
            # Open-handed playing. Only the player's left hand can reach
            # the hat and ride. Only the right hand plays the crash.
            right_gap,left_gap = t-last[0],t-last[1]
            play_crash = crash and right_gap>=.30
            if snare or (tom and t-last_kick>.065 and not metal):
                # Leave the cymbal hand free on a simultaneous accent.
                side = int(play_crash)
                if not snare and right_gap<.35 and left_gap>=max(.16,right_gap):
                    if self.hands[0].events[-1][0]=='tom':
                        side = 1
                if t-last[side]<.136 and t-last[1-side]>=.136:
                    side = 1-side
                if t-last[side]>=.115:
                    self.hands[side].add(t,max(snare,tom),'snare' if snare else 'tom')
                    last[side] = t
            if metal:
                if play_crash and t-last[0]>=.115:
                    side,name = 0,'crash'
                else:
                    side,name = 1,'ride' if crash and left_gap>=.18 else 'hat'
                if t-last[side]>=.115:
                    self.hands[side].add(t,metal,name)
                    self.metal[name].add(t,metal)
                    last[side] = t
                    if name in ('crash','ride'):
                        last_crash = t

        windows = list(drop_windows(grid, builds))
        for hand in self.hands:
            hand.plan_windups(windows)
        entrances = {end for _,end in windows}
        entrances.update(beats[offset+i] for i in riff_starts if 0<=offset+i<len(beats))
        self.performance = Performance(grid,self.hands,self.kicks,entrances,drops)

    def _play_kit(self, t, j, snare, tom, cymbals, last):
        """Keep the detected surface even when the other hand is busy."""
        closed, opened, ride, crash = map(float, cymbals[:,j])
        left_name = 'ride' if ride >= max(closed, opened) else 'hat'
        left_power = max(ride, closed, opened)
        # Reserve a hand for an accent one column later, allowing 20 ms of
        # detector jitter between the two simultaneous drum and cymbal hits.
        next_crash = cymbals[3,j:j+2].max()
        free = [t-prev >= .115 for prev in last]
        if snare or tom:
            side = int(next_crash>left_power)
            if tom and not snare and not next_crash and not left_power:
                side = int(last[1]<last[0])
            if not free[side]:
                side = 1-side
            if free[side]:
                name = 'snare' if snare>=tom else 'tom'
                self.hands[side].add(t,max(snare,tom),name)
                last[side] = t
                free[side] = False
        for side, (name,power) in enumerate((('crash',crash),(left_name,left_power))):
            if not power or not free[side]:
                continue
            lane = self.metal[name]
            hand = self.hands[side]
            if name=='hat' and opened>closed:
                lane.open_hats.add(len(lane.times))
                hand.open_hats.add(len(hand.times))
            hand.add(t,power,name)
            lane.add(t,power)
            last[side] = t

    def expression(self,t):
        blink = max(smooth(1.-abs((t%4.83)-2.34)/.085),
                    smooth(1.-abs((t%11.23)-8.42)/.10))
        return (blink,self.hands[0].pressure(t),self.hands[1].pressure(t),.004*sin(3.21*t))

    def accent_nod(self, t, lower, upper_pitch, nod):
        """Replace the regular nod at a crash, compensating for torso pitch."""
        crash_pitch,mix = self.hands[0].crash_nod(t)
        return nod + mix*(crash_pitch-lower-upper_pitch-nod)

    def head_pulse(self, t, phase, activity, heavy):
        """Signed world pitch for the guitarist, without arm IK or idle glances."""
        if self.performance.drive is None:
            return 0., 0.
        level,lower,upper,nod,_,_ = self.performance.body(t,phase,activity,heavy)
        pitch = lower+upper+self.accent_nod(t,lower,upper,nod)
        return smooth((level-.45)/.65), tanh((pitch-22.)/23.)

    def pose(self, t, phase, activity, heavy):
        perf = self.performance
        level,lower,upper_pitch,nod,sway,breath = perf.body(t,phase,activity,heavy)
        strokes = [hand.swing(t) for hand in self.hands]
        efforts = []
        for side,(hand,stroke) in enumerate(zip(self.hands,strokes)):
            if side:
                # The ride is already high. Keep the elbow below the shoulder
                # and let the forearm and grip handle the short approach.
                ride = (1.-stroke.blend)*(stroke.start=='ride')+stroke.blend*(stroke.end=='ride')
                if ride:
                    stroke = strokes[side] = stroke._replace(
                        shoulder=stroke.shoulder*(1.-.85*ride),
                        forearm=stroke.forearm*(1.-.60*ride),
                        arc=stroke.arc*(1.-.48*ride))
            compact = hand.central_run(t,stroke)
            if compact:
                # Keep IK for changing targets, but remove the shoulder shrug
                # and the high arm override. Preserve the wrist flick.
                fore = stroke.forearm
                strokes[side] = stroke._replace(
                    shoulder=stroke.shoulder*(1.-compact),
                    forearm=fore+compact*(16.*tanh(fore/18.)-fore))
            efforts.append((1.-compact)*hand.effort(t,level,stroke) if compact<1. else 0.)
        lifts = [s.shoulder/11.*(.22+.78*e) for s,e in zip(strokes,efforts)]
        turn = lifts[1]-lifts[0]
        aim = tanh(sum(hand.focus(t,i) for i,hand in enumerate(self.hands)))
        look = tanh(sum(hand.focus(t+.10,i) for i,hand in enumerate(self.hands)))
        # Quiet gaps: relax the shoulders and let the gaze wander between
        # the kit and the other player. Do not schedule any new stick strokes.
        rest = 1.-smooth(level/.86)
        if rest:
            # Give the next target priority before the stick starts to rise.
            for hand in self.hands:
                i = bisect_right(hand.times,t)
                if i<len(hand.times):
                    rest *= smooth((hand.times[i]-t-.40)/.38)
                if i:
                    rest *= smooth((t-hand.times[i-1]-.34)/.38)
        glance = rest*(smooth((sin(.68*t)-.22)/.68)-.65*smooth((sin(.95*t+2.)-.42)/.55))
        sway += .48*rest*sin(1.09*t)
        nod += rest*(2.3*sin(1.44*t)+3.6*abs(glance))
        seat = Matrix()
        seat.translate(0., SETBACK, 0.)
        # All spine pivots are in bind space. Keep the pelvis on the stool.
        spine = seat*rotate(V(0,1.54,.84),lower,1.4*sway,1.*sway+2.6*aim)
        torso = spine*rotate(V(0,1.51,1.16),upper_pitch,
                             8.5*turn+6.*aim,1.6*turn+1.3*aim+.4*breath)
        nod = self.accent_nod(t,lower,upper_pitch,nod)
        eye = eye_contact(t,11.3,4.7,2.7)*(1.-smooth((abs(lower+upper_pitch+nod)-12.)/19.))
        eye *= 1.-self.hands[0].crash_nod(t)[1]
        neck_yaw = -4.*turn+6.*look+3.*glance
        face_yaw = 10.*look-3.*turn+2.*sin(t*1.35)+10.*glance
        if eye:
            up,across = sightline(torso,0.,4.)
            nod += .84*eye*(up-nod)
            neck_yaw += eye*(.4*across-neck_yaw)
            face_yaw += eye*(.6*across-face_yaw)
        neck_pitch = .42*nod-.14*max(0.,nod-12.)
        neck = torso*rotate(V(0,1.47,1.49),neck_pitch,neck_yaw,-1.7*sway)
        head = neck*rotate(V(0,1.43,1.62),nod-neck_pitch,face_yaw,
                           -2.*aim+.8*sin(t*2.7)+2.*glance)
        def hair_drive(at):
            pitch,amount = self.hands[0].crash_nod(at)
            return (1.-amount)*perf.bang(at)+amount*(pitch-10.)
        swing = hair_drive(t)

        def hair(side):
            # Two delays and an analytic, decaying recoil keep seeking deterministic.
            delay = .085+.016*side
            past,wind,ring = perf.impulse(t-delay)
            follow,_,_ = perf.impulse(t-.035)
            lag = sin(tau*(phase-.11+.035*side))*smooth(level)
            flick = (past-follow)*18.+ring*12.-wind*2.
            # Delayed motion relative to the skull, followed by a smaller
            # counter-swing. Different delays keep both sides out of phase.
            trail = hair_drive(t-delay)
            recoil = hair_drive(t-2.15*delay)
            drag = .82*(trail-swing)+.33*(trail-recoil)
            flick += drag+2.*rest*sin(2.4*t+side)
            pitch = 33.*tanh((flick+lag*(3.+3.*level))/33.)
            return head*rotate(V(0,1.49,1.87),pitch,3.*sway+side*(2.*lag+.18*drag),
                               4.*sway+side*(3.*ring+.13*drag))
        joints = [Matrix(),torso,head,hair(-1)]
        sticks = []
        shoulders = []
        for side,stroke in enumerate(strokes):
            sign = 1. if side else -1.
            shoulder = torso*rotate(V(0,1.50,1.41),0.,-sign*5.*lifts[side],
                                    -sign*(11.*lifts[side]+.9*breath))
            shoulders.append(shoulder)
            upper,fore,hand,stick = arm(side,shoulder,stroke,efforts[side],
                                        self.hands[side].crash_sweep(t))
            joints.extend((upper,fore,hand))
            sticks.append(stick)
        crash = self.metal['crash'].vibration(t,5.)
        ride = self.metal['ride'].vibration(t,6.)
        hats = self.metal['hat']
        opened = bisect_right(hats.times,t)-1 in hats.open_hats
        hat = hats.vibration(t,7. if opened else 10.)*(1.55 if opened else 1.)
        joints.extend([rotate(V(-1.06,.46,1.77),10*crash,0.,13*crash),
                       rotate(V(1.13,.45,1.67),9*ride,0.,-9*ride),
                       rotate(V(.904,.77,1.39),4*hat,0.,7*hat)])
        kicks = []
        pedals = [lane.pedal(t) for lane in self.kicks]
        for lane in self.kicks:
            age,amp = lane.age(t)
            kicks.append(amp*exp(-20*age))
            m = Matrix()
            m.translate(0.,-.019*lane.vibration(t,17.),0.)
            joints.append(m)
        joints.extend([rotate(V(-.51,.54,.27),-23*(1-pedals[0])),
                       rotate(V(-.49,1.12,.08),9*pedals[0]),hair(1),
                       rotate(V(.412,.54,.27),-23*(1-pedals[1])),
                       rotate(V(.432,1.12,.08),9*pedals[1]),seat])
        joints.extend(sticks)
        joints.extend((*shoulders,spine,neck))
        return joints, tuple(kicks)
