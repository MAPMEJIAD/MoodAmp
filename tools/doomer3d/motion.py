"""Layered 4/4 performance. Evaluated at absolute times, including the loop boundary."""
import random
from math import cos,sin,pi,tau,floor,atan2,hypot,degrees
from mathutils import Vector as V
from solve import Pose, X, Y, Z, ease, mix, sat
import config as c

SECONDS=240./c.BPM
DURATION=c.BARS*SECONDS
SIX=(1.,0.,.78,.57,0.,.69,.92,.59)
CHORDS=[
    (1,(.011,.003,-.006,-.013),(0,0,.002,.013)),
    (3,(.005,.014,-.001,-.010),(0,.009,0,.001)),
    (2,(-.001,.011,.005,-.012),(.007,0,0,.004)),
    (4,(.009,.006,.003,-.014),(0,0,.006,0)),
    (5,(.012,-.004,.003,-.006),(0,.003,0,.016)),
]
FRETS=(.609,.570,.534,.501,.469,.439)
def fret_position(f):
    i=max(1,min(5,c.LEFT_HAND_MAX_FRET,max(c.LEFT_HAND_MIN_FRET,f)))
    return FRETS[i]+.007-.038

def gaze_plan(rng):
    # Choose weighted states and durations conditioned on fitting a seamless cycle.
    states=list(c.GAZE)
    for _ in range(5000):
        left=c.BARS
        plan=[]
        while left:
            choices=[k for k in states if c.GAZE[k][0]<=left and (not plan or plan[-1][1]!=k)]
            if not choices:break
            key=rng.choices(choices,weights=[c.GAZE[k][2] for k in choices])[0]
            lo,hi,_=c.GAZE[key]
            bars=rng.randint(lo,min(hi,left))
            plan.append(((c.BARS-left)*SECONDS,key))
            left-=bars
        if not left and plan[0][1]=='far' and plan[-1][1]=='down' and set(x[1] for x in plan)==set(states):
            return plan
    return [(0.,'far')]
class Performance:
    def __init__(self):
        rng=random.Random(c.SEED)
        self.gaze=gaze_plan(rng)
        self.blinks=[]
        t=rng.uniform(1,3)
        while t<DURATION-.75:
            self.blinks.append(t)
            if rng.random()<.19:self.blinks.append(t+.255)
            t=self.blinks[-1]+rng.uniform(c.BLINK_INTERVAL_MIN,c.BLINK_INTERVAL_MAX)
        self.harmony=[0,1,2,3,4,1,3,0,4,3,1,2,3,3,4,2][:c.BARS]
        while len(self.harmony)<c.BARS:self.harmony.append(rng.randrange(len(CHORDS)))
        self.pause=self.gaze[-1][0]+SECONDS if len(self.gaze)>1 else DURATION-3*SECONDS
    def blink(self,t):
        if not c.ENABLE_BLINKING:return 0.
        amount=.035*(1+sin(tau*5*t/DURATION))
        for start in self.blinks:
            u=t-start
            if 0<u<.212:amount+=.77*ease(u/.072)*ease((.212-u)/.14)
        return min(.803,amount)
    def chord(self,bar):
        # Release, change position, then settle the fingers in a slight cascade.
        idx=round(bar)
        n=self.harmony[(idx-1)%c.BARS]
        k=self.harmony[idx%c.BARS]
        t=(bar-idx)*SECONDS
        a,b=CHORDS[n],CHORDS[k]
        start,end=fret_position(a[0]),fret_position(b[0])
        # Larger shifts begin a little earlier, after unloading the pads.
        lead=max(0.,abs(end-start)-.065)*1.9
        u=ease((t+.196+lead)/(.21+lead))
        x=mix(start,end,u)
        strings,lifts=[],[]
        for i in range(4):
            time=t-.016*i
            f=ease((time+.214+lead)/(.20+lead))
            strings.append(mix(a[1][i],b[1][i],f))
            release=ease((time+.314+lead)/.117)*ease((.067-time)/.107) if n!=k else 0
            lifts.append(mix(a[2][i],b[2][i],f)+release*(.008+i*.002))
        return x,strings,lifts
    def strum(self,p,bar,pause):
        slot=bar*8
        pulse=pi*slot
        u=slot-floor(slot)
        now=SIX[floor(slot)%8]
        nxt=SIX[(floor(slot)+1)%8]
        weight=mix(now,nxt,ease(u))
        wave=sin(pulse+.135*sin(2*pulse)+.037*sin(tau*bar))
        stroke=-(.023+.009*weight+.002*cos(bar*tau/4))*wave
        # A lighter return stroke with the same string-crossing times.
        stroke*=1-.16*max(0.,-wave)
        stroke=mix(stroke,-.011,pause)
        # Clear strings on the two silent passes. Blend the clearance near
        # each reversal so even the softer upstrokes engage the strings.
        ghost=mix(float(now==0),float(nxt==0),ease((u-.32)/.36))
        # Follow the shallow slope of the strings as the arc travels
        # along the pickups (1.4% string slope, about 1.75:1 arc travel).
        lift=.0022-.014*1.75*stroke+.013*ghost
        # Wrist trails the forearm through each reversal, then settles at rest.
        tilt=4+(12*wave-6.2*cos(pulse)+.6*sin(tau*bar))*(1-pause)
        roll=2.2+2.25*cos(pulse-.22)*(1-pause)
        p.strum(stroke,mix(lift,.006,pause),tilt,roll,pause,pulse)
    def gaze_at(self,t,delay):
        if not c.ENABLE_GAZE_CONTROL:return 0.,0.
        t=(t-delay+1.22)%DURATION
        i=max(k for k,(time,_) in enumerate(self.gaze) if t>=time)
        u=ease((t-self.gaze[i][0])/c.GAZE_TRANSITION_TIME)
        return tuple(mix(float(self.gaze[i-1][1]==k),float(self.gaze[i][1]==k),u) for k in ('down','hand'))
    def pose(self,seconds,live=False):
        t=seconds%DURATION
        bar=t/SECONDS
        beat=4*bar
        slow=tau*t/DURATION
        pause=ease((t-self.pause+.32)/.62)*ease((self.pause+1.64*SECONDS-t)/.72)
        if live:pause=0.
        inhale=sin(pi*sat((t-self.pause)/max(1.,SECONDS*1.65)))**2
        breath=sin(round(DURATION*c.BREATHING_RATE/60)*slow)+.83*inhale if c.ENABLE_BREATHING else 0.
        rock=c.BODY_SWAY_AMPLITUDE*(.63*sin(pi*beat-.32)+.37*sin(slow*3))*(1-pause) if c.ENABLE_BODY_SWAY else 0.
        tap=4.8*ease((sin(slow*3)+.2)*1.3)*(.5-.5*cos(tau*beat))**2*(1-pause) if c.ENABLE_FOOT_TAPPING else 0.
        cloth=(.6*sin(pi*beat-1.11)+.4*sin(slow*3-.4))*(1-pause) if c.ENABLE_CLOTH_DYNAMICS else 0.
        p=Pose()
        p.seat(rock,breath,tap,cloth)
        p.instrument()
        x,strings,lifts=self.chord(bar)
        p.fret(x,0,strings,lifts)
        self.strum(p,bar,pause)
        ground,hand=self.gaze_at(t,.18)
        eye_ground,eye_hand=self.gaze_at(t,0)
        target=p.g((x,-.033,.002))
        v=target-(p.p['Chest']+V((0,-.116,.315)))
        yaw=degrees(atan2(v.x,-v.y))
        pitch=degrees(atan2(v.z,hypot(v.x,v.y)))
        head_pitch=-4+breath*.45-ground*(c.LOOK_DOWN_ANGLE*.62-4)+hand*(pitch*.71+4)
        head_yaw=-13+3*sin(slow*3)+ground*15+hand*(.68*yaw+13)
        p.look(-head_pitch,head_yaw,eye_ground*(c.LOOK_DOWN_ANGLE-4)-pitch*eye_hand+head_pitch+1.5,
               -13+2*sin(7*slow)+eye_ground*15+eye_hand*(yaw+13)-head_yaw)
        p.breath=sat((breath+1)*.44) if c.ENABLE_BREATHING else 0.
        p.target=target
        p.blink=self.blink(t)
        return p
