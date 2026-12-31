"""Scarlet: deterministic bass phrasing and two-link rig in stage metres."""
from bisect import bisect_right
from math import sin, cos, pi, tau, exp
import numpy as np
from scipy.ndimage import gaussian_filter1d
from PySide6.QtGui import QMatrix4x4 as Matrix, QVector3D as V

from .audience import contact as eye_contact, sightline
from .rhythm import MIX_ROWS, STEM_ROWS

ARMS = ((V(-.092,.033,.787),V(-.165,-.034,.65),V(-.093,-.145,.608)),
        (V(.092,.033,.787),V(.154,-.01,.636),V(.212,-.097,.614)))
LEGS = tuple((V(s*.062,.031,.478),V(s*.056,-.001,.26),V(s*.051,.021,.081)) for s in (-1,1))
NECK = V(.891,0,.454)
BRIDGE = (-.064,-.104,.545)


def smooth(x):
    x = min(1.,max(0.,x))
    return x*x*(3.-2.*x)


def plan(events, levels):
    if not len(events):
        return []
    times,notes,powers,durations = events.T
    valid = np.ones(len(events),bool)
    if levels is not None and len(levels)>=STEM_ROWS:
        meter = levels[MIX_ROWS+2]
        frames = np.minimum(len(meter)-1,(times*50).astype(int))
        valid &= gaussian_filter1d(meter,1.3)[frames] > max(.0004,.085*np.percentile(meter,90))
    result = []
    position = 5
    for t,n,power,duration in events[valid]:
        n = int(n)
        while n<28:
            n += 12
        # Stay in the same four-fret box if the next string can reach.
        options = [(n-base,i) for i,base in enumerate((28,33,38,43)) if 0<=n-base<=17]
        if not options:
            continue
        fret,string = min(options,key=lambda pair:abs(pair[0]-position-1)+.26*pair[1])
        position = max(1,min(11,min(fret,max(position,fret-3)))) if fret else position
        result.append((float(t),float(power),float(duration),string,position,max(0,min(3,fret-position))))
    return result


class BassTrack:
    def __init__(self, events=(), levels=None, beats=(), offset=0, shared=()):
        self.events = plan(events,levels)
        self.times = [e[0] for e in self.events]
        # Correct only conflicting estimates of an existing ensemble attack.
        # Never invent bass notes on a crash or quantise independent runs.
        for guitar,drum in shared:
            i = bisect_right(self.times,guitar)
            choices = range(max(0,i-1),min(len(self.times),i+1))
            j = min(choices,key=lambda k:abs(self.times[k]-guitar),default=None)
            if j is None or abs(self.times[j]-guitar)>.030001:
                continue
            if abs(self.times[j]-drum)>.030001:
                self.times[j] = guitar
                self.events[j] = (guitar,*self.events[j][1:])
        # Blend subdivisions on the audio timeline, including after a seek.
        self.beats = beats
        self.rates = (gaussian_filter1d(1./np.maximum(.15,np.diff(beats)),2.)
                      if len(beats)>1 else ())
        self.offset = offset
        self.accents,self.heel_repeats = self._plan_accents(levels,offset)
        self.landings = [t for t,_ in self.accents]
        self.pattern = []
        last = -1
        for k,t in enumerate(self.times):
            fast = k>=3 and t-self.times[k-3]<.39
            if k and t-self.times[k-1]>.62:
                last = -1
            last = (last+1)%(3 if fast else 2)
            self.pattern.append(last)

        # A two-bar bass phrase can carry a lean without following every note.
        self.phrase_beats = self.beats[offset::8]
        self.phrase_drive = []
        for start in self.phrase_beats:
            i = bisect_right(self.times,start-.09)
            j = bisect_right(self.times,start+min(4.,8./self.tempo(start))-.09)
            power = sum(e[1] for e in self.events[i:j])
            self.phrase_drive.append(smooth((power-1.)/4.))

        self.braces = self._plan_braces(levels)
        self.solo_landings = set()
        self.fill_jumps = []

    def plan_fill_jumps(self,hands):
        """Use actual stick contacts, including short fills without roll tags."""
        self.fill_jumps = []
        run = []
        for t,name,side in sorted((t,name,side) for side,h in enumerate(hands)
                                  for t,(name,_) in zip(h.times,h.events)):
            if run and t-run[-1][0]>.26:
                run.clear()
            if name in ('snare','tom'):
                if not run or t-run[-1][0]>.035:
                    run.append((t,side))
                continue
            if (name=='crash' and len(run)>=4 and t-run[0][0]>=.32
                    and len({arm for _,arm in run})==2):
                self.fill_jumps.append(t)
            run.clear()

    @staticmethod
    def _windup(dt):
        return smooth((dt+.56)/.34)*(1.-smooth((dt+.22)/.20))

    def _jump_phase(self,t):
        i = bisect_right(self.fill_jumps,t+.60)
        if not i:
            return 1.,0.
        if i>1 and t<self.fill_jumps[i-2]+.10:
            i -= 1
        dt = t-self.fill_jumps[i-1]
        mix = smooth((dt+.60)/.15)*(1.-smooth((dt-.45)/.30))
        return dt,mix

    def plan_handoffs(self,landings):
        """Decide once per windup, never switch leaders halfway through it."""
        self.solo_landings.clear()
        for hit in landings:
            # At the start of the ensemble crossfade, Scarlet may already
            # be inside a two-bar bow. Finish it and mark the hit in place.
            start = hit-.95
            j = bisect_right(self.phrase_beats,start)-1
            if j<0 or self.phrase_drive[j]<.45:
                continue
            if any(a<=start<b for a,b in self.braces):
                self.solo_landings.add(hit)

    def performance_phrase(self,t,heavy,shared,independence,together,hit):
        if independence<.0001:
            return shared
        occupied = hit in self.solo_landings
        mix = independence if occupied else independence*(1.-together)
        if mix<.0001:
            return shared
        own = self.own_phrase(t,heavy)
        result = [x+mix*(y-x) for x,y in zip(shared,own)]
        if occupied:
            # Carry the accent through the existing pose, without resetting
            # the spine or the local half-time clock.
            result[3] = shared[3]
            result[5] = shared[5]
        return tuple(result)

    def _plan_braces(self,levels):
        """Plant once for a run of strong bass phrases, not isolated accents."""
        if levels is None or not self.times:
            return []
        runs = []
        for i,start in enumerate(self.phrase_beats):
            if self.phrase_drive[i]<.45:
                continue
            end = self.phrase_beats[i+1] if i+1<len(self.phrase_beats) else self.beats[-1]
            a,b = max(0,round(start*50)),round(end*50)
            part = levels[:,a:b]
            strong = np.flatnonzero((part[4]>=3)&(part[6]>.53)&(part[1]>.1))
            if len(strong)<45:
                continue
            for group in np.split(strong,np.flatnonzero(np.diff(strong)>28)+1):
                if len(group)<45:
                    continue
                begin,finish = (a+group[0])/50.,(a+group[-1]+1)/50.
                if runs and begin-runs[-1][1]<1.65:
                    runs[-1] = (runs[-1][0],finish)
                else:
                    runs.append((begin,finish))
        return runs

    def stance(self,t):
        """Step out in succession and reverse the steps after the last nod."""
        for begin,end in self.braces:
            if begin-.64<=t<=end+.72:
                phase = min(t-begin+.64,end+.72-t)
                return smooth(phase/.30),smooth((phase-.30)/.30)
        return 0.,0.

    def own_phrase(self,t,heavy):
        """Bass-led weight transfer and half-time nods on the song's beat grid."""
        if len(self.beats)<2 or not self.times:
            return (0.,0.,0.,0.,0.,0.,.12)
        i = min(len(self.beats)-2,max(0,bisect_right(self.beats,t)-1))
        beat = i-self.offset+(t-self.beats[i])/(self.beats[i+1]-self.beats[i])
        j = bisect_right(self.phrase_beats,t)-1
        if j<0:
            return (0.,0.,0.,0.,0.,0.,.12)
        phase = beat-8*j
        drive = self.phrase_drive[j]
        # Sink over two beats and come up over three. The neck follows the
        # low notes with a wider arc than the hips. Release before a rest.
        near = bisect_right(self.times,t)
        prev = t-self.times[near-1] if near else 10.
        nxt = self.times[near]-t if near<len(self.times) else 10.
        live = max(1.-smooth((prev-.55)/.85),smooth(1.-nxt/.55))
        shape = smooth(phase/2.)*smooth((8.-phase)/3.)
        depth = .79*drive*heavy*shape*live
        lag = .1*self.tempo(t)
        wave = cos(pi*(beat-.06))
        neck = cos(pi*(beat-.06-lag))
        return depth,1.,wave,0.,neck,0.,lag

    def _accent_power(self,levels,t):
        j = round(t*50)
        if j<24 or j+20>=levels.shape[1]:
            return 0.
        if levels[4,j]<3 or levels[6,j]<.54 or levels[1,j-18:j+12].mean()<.5:
            return 0.
        if levels[18,j-6:j+6].max()<1.:
            return 0.
        # A kick alone must not trigger the move.
        left = bisect_right(self.times,t-.105)
        right = bisect_right(self.times,t+.105)
        return max((e[1] for e in self.events[left:right]),default=0.)

    def _plan_accents(self,levels,offset):
        """Start on a hip circle and echo up to two matching half-bar accents."""
        cues,repeats = [],[]
        if levels is None or len(levels)<=18 or not self.times:
            return cues,repeats
        last_jump = -100
        for k in range(offset+8,len(self.beats)-1,8):
            t = float(self.beats[k])
            if cues and t-cues[-1][0]<6.:
                continue
            power = self._accent_power(levels,t)
            if power<.57:
                continue
            # Require room on either side of the landing for a small jump.
            jump = (power>=.77 and self.rates[k]<=2.05 and
                    min(t-self.beats[k-1],self.beats[k+1]-t)>.44 and k-last_jump>=32)
            if jump:
                last_jump = k
            else:
                previous = t
                for beat in self.beats[k+2:k+5:2]:
                    at = float(beat)
                    if not .84<=at-previous<=1.5 or self._accent_power(levels,at)<.57:
                        break
                    repeats.append(at)
                    previous = at
            cues.append((t,bool(jump)))
        return cues,repeats

    @staticmethod
    def _heel_roll(dt):
        return smooth((dt+.44)/.28)*(1.-smooth((dt+.16)/.16))

    def footwork(self,t,flourish=1.):
        """Allow another heel roll while the first deep bend is still releasing."""
        heel,air,tuck,bend = self._main_footwork(t)
        i = bisect_right(self.heel_repeats,t+.44)
        if i:
            dt = t-self.heel_repeats[i-1]
            if dt<.40:
                heel = self._heel_roll(dt)
                # Keep the weight on the beat without repeating the full bow.
                pulse = smooth(1.+dt/.22) if dt<0. else 1.-smooth(dt/.40)
                bend += (1.-bend)*.45*pulse
        heel,air,tuck = heel*flourish,air*flourish,tuck*flourish
        dt,mix = self._jump_phase(t)
        if mix:
            # Low hop into the crash. Knees absorb the weight after contact.
            u = min(1.,max(0.,1.+dt/.16))
            crouch = .024*self._windup(dt)
            crouch += .065*smooth((dt+.09)/.18)*(1.-smooth((dt-.10)/.49))
            heel += mix*(.28*smooth((dt+.26)/.10)*(1.-smooth(u))-heel)
            air += mix*(.014*4.*u*(1.-u)-air)
            tuck += mix*(crouch-tuck)
        return heel,air,tuck,bend

    def _main_footwork(self,t):
        i = bisect_right(self.landings,t+.48)
        if not i:
            return 0.,0.,0.,0.
        at,jump = self.accents[i-1]
        dt = t-at
        if dt>=.90:
            return 0.,0.,0.,0.
        bend = smooth(1.+dt/.24) if dt<0. else 1.-smooth(dt/.90)
        if jump:
            # Give the higher arc more flight time while landing on the same beat.
            flight = .226
            launch = smooth((dt+.36)/(.36-flight))
            u = min(1.,max(0.,(dt+flight)/flight))
            air = .032*4.*u*(1.-u)
            heel = launch*(1.-smooth(u))
            tuck = .014*smooth((dt+.48)/.12)*(1.-launch)
            tuck += .017*smooth(dt/.085)*(1.-smooth((dt-.085)/.26))
        else:
            heel = self._heel_roll(dt)
            air = tuck = 0.
        return heel,air,tuck,bend

    def tempo(self,t):
        j = max(0,bisect_right(self.beats,t)-1)
        rate = 2.
        if len(self.rates):
            j = min(j,len(self.rates)-1)
            u = smooth((t-self.beats[j])*self.rates[j])
            rate = self.rates[j]*(1.-u)+self.rates[min(j+1,len(self.rates)-1)]*u
        return rate

    def drive(self,t,heavy):
        rate = self.tempo(t)
        density = accent = 0.
        for k in range(bisect_right(self.times,t-.65),bisect_right(self.times,t+.65)):
            dt = t-self.times[k]
            density += smooth(1.-abs(dt)/.65)
            # Only the picking wrist follows individual notes.
            accent = max(accent,self.events[k][1]*smooth(1.-abs(dt)/(.085 if dt<0 else .155)))
        pace = (.28+.44*heavy+.26*smooth(density/2.))* (1.-.84*smooth((rate-2.2)/.85))
        return pace,accent

    def hands(self,t):
        i = bisect_right(self.times,t)
        fingers = [0.,0.,0.]
        hit = 0.
        grip = 5.
        string = digit = 0
        hold = 0.
        if i:
            at,power,duration,string,grip,digit = self.events[i-1]
            age = t-at
            hold = 1.-smooth((age-duration)/.17)
            hit = power*exp(-age*12.)
        if i<len(self.times):
            at,_,_,s,next_grip,d = self.events[i]
            fraction = smooth(1.-(at-t)/min(.16,.82*(at-self.times[i-1]) if i else .16))
            grip += (next_grip-grip)*fraction
            if at-t<.044:
                digit,string = d,s
            hold = max(hold,fraction)
        for k in range(max(0,i-2),min(i+1,len(self.times))):
            at,power,duration,*_ = self.events[k]
            dt = t-at
            if -.066<dt<.136:
                # Cock, pull through the string, follow through and release.
                v = -.26*smooth((dt+.066)/.029)+1.26*smooth((dt+.037)/.046)
                v *= 1.-smooth((dt-.019)/min(.117,.55*duration+.036))
                fingers[self.pattern[k]] += (.65+.35*power)*v
        return grip,string,digit,hold,hit,fingers

    def pose(self,t,beat,activity,heavy,phrase=(0.,0.,0.,0.)):
        depth,rock,wave,accent = phrase[:4]
        head_wave,head_accent,delay = phrase[4:] or (wave,accent,.11)
        from .stage import move,turn,limb
        grip,string,digit,hold,hit,fingers = self.hands(t)
        a = min(1.,max(0.,activity))
        pace,groove = self.drive(t,heavy)
        # A string release must not lift the entire skeleton. Reserve the
        # individual attack and mute envelopes for the playing hand.
        weight = heavy*a
        # Leave Charlie's shared deep folds intact. Superimpose no second bow.
        flourish = (1.-depth)*a
        heel,air,tuck,bend = self.footwork(t,flourish)
        bend *= flourish
        fold = depth*a
        push = fold*wave+(1.-fold)*accent*a
        if self.events:
            last = bisect_right(self.times,t)-1
            elapsed = t-self.times[last] if last>=0 else 20.
        else:
            elapsed = 20.
        vibrate = exp(-elapsed*18.)*sin(tau*elapsed*13.)
        breath = sin(t*1.63)
        swing = sin(pi*.5*beat-.38)
        broad = .5+.5*cos(pi*(beat-.035)+.12*sin(.51*beat))
        # Only the neck trails the torso. Preserve the arm and bass clocks.
        h = beat-delay
        slow = .5+.5*cos(pi*(h-.035)+.12*sin(.51*h))
        quick = .5+.5*cos(tau*(h-.025))
        # Half time above 110 BPM. Fade the subdivision across the threshold.
        half = smooth((self.tempo(t)*60.-98.)/12.)
        nod = slow+.82*pace*(1.-half)*(quick-slow)
        circle = (beat/8.)*tau
        if len(self.beats)>1:
            j = max(0,min(len(self.beats)-2,bisect_right(self.beats,t)-1))
            circle = (j-self.offset+(t-self.beats[j])/(self.beats[j+1]-self.beats[j]))*tau/8.
        stance = self.stance(t)
        dt,jump = self._jump_phase(t)
        if jump:
            # Complete a simultaneous stance change in flight, both soles down on impact.
            target = self.stance(t-dt+.15)
            blend = jump*smooth((dt+.30)/.30)
            stance = tuple(x+blend*(round(y)-x) for x,y in zip(stance,target))
        planted = max(stance)
        orbit = a*(1.-depth)*(1.-.75*planted)
        sway = .004*sin(t*.89)+a*((.022+.009*heavy)*swing+.007*sin(.78*beat))
        # Rotate both boots about the toe line. Only the flight moves that line.
        foot = turn(move(0.,0.,air),(0.,-.074,0.),20.*heel)
        feet = []
        for sign,spread,leg in zip((-1,1),stance,LEGS):
            ankle = leg[2]
            step = move(sign*.079*spread,0.,.024*sin(pi*spread))
            feet.append(turn(step,ankle.toTuple(),0.,0.,sign*9.*spread)*foot)
        rise = foot.map(LEGS[0][2]).z()-LEGS[0][2].z()
        hip = move(.024*orbit*sin(circle),-.014*orbit*cos(circle)-.014*heel,
                   rise-.006*orbit-tuck-(.017+.006*fold)*planted)
        hip = turn(hip,(0.,.03,.48),0.,0.,5.*orbit*sin(circle))
        lean = 2.+a*4.+weight*(5.+13.*broad)
        lean += fold*(55.-lean)+6.*push
        lean += (51.-lean)*bend
        wind = self._windup(dt)
        slam = smooth((dt+.205)/.245)*(1.-smooth((dt-.18)/.56))
        lean += (9.-lean)*wind+(68.-lean)*slam
        chest = turn(hip,(0.,.02,.52),lean,125*sway,-9*swing*a)
        glance = smooth((cos(beat*pi/8.-1.5)-.55)/.4)*a
        chin = a*(nod*14.-6.)+weight*(33.*nod-13.)
        chin -= 5.*weight*(1.-nod)
        head_push = fold*head_wave+(1.-fold)*head_accent*a
        chin = chin*(1.-fold*rock)+18.*head_push+5.*min(0.,head_push)-5.*fold
        chin += 10.*bend-10.*heel
        pitch = 2.+breath+9.*glance*(1.-fold)+chin
        yaw = 8.+17.*glance*(1.-fold)+6.*sin(.93*t)+6.*a*swing
        # The stage camera looks down by seven degrees and is offset in yaw.
        available = (1.-smooth((abs(lean)-18.)/22.))*(1.-jump)
        eye = eye_contact(t,9.7,6.2,3.1)*available
        if eye:
            up,across = sightline(chest,9.,7.)
            pitch += eye*(up+.18*chin-pitch)
            yaw += eye*(across-yaw)
        # Neck follows the torso through the landing.
        pitch += (-12.-pitch)*wind+(22.-pitch)*smooth((dt+.12)/.19)*(1.-smooth((dt-.12)/.45))
        head = turn(chest,(0.,.022,.825),pitch,-95*sway,yaw)
        lag = weight*(12.-6.*pace)*sin(pi*(beat-.12))+a*(1.+3.*pace)*sin(tau*(beat-.085))
        lag += 9.*push
        bones = [feet[0],hip,chest,head]
        for side in (-1,1):
            bones.append(turn(chest,(0.,.055,.89),-.53*lean+lag*.62,side*lag*.26,side*4.*breath))
        bones.append(turn(hip,(0.,0.,.51),2*breath,-130*sway,4.*a*swing))
        for leg,boot,sign,spread in zip(LEGS,feet,(-1,1),stance):
            bones.extend(limb(*leg,hip,boot,-sign*13.*spread))
        lift = weight*(3.+3.*cos(pi*(beat-.10)))+a*1.4*sin(pi*.5*beat-.64)
        bass = turn(hip,(0.,.02,.52),(.60+.25*(fold+bend))*lean,-lift,1.8*breath)
        # Raise the neck in world space even when the shoulders are pitched forward.
        bass = turn(Matrix(),bass.map(V(*BRIDGE)).toTuple(),0.,-13.*(fold+bend))*bass
        bass = move(-.004*breath,-.016-.0009*lean,.002*breath) * bass
        bones.append(bass)
        pluck = turn(bass*move(0.,0.,.018),ARMS[0][2].toTuple(),2.*hit+1.6*groove,-4.*hit-2.*groove,3.*(1.-hold))
        slide = .52*(2**(-grip/12.)-2**(-5/12.))
        fret = bass*move(*(NECK*max(-.081,min(.052,slide))).toTuple())
        # At the outer frets let the strap yield before the elbow locks.
        shoulder,elbow,wrist = ARMS[1]
        span = fret.map(wrist)-chest.map(shoulder)
        reach = .975*((shoulder-elbow).length()+(elbow-wrist).length())
        if span.length()>reach:
            correction = move(*(span.normalized()*reach-span).toTuple())
            bones[11] = correction*bass
            pluck,fret = correction*pluck,correction*fret
        for arm,target in zip(ARMS,(pluck,fret)):
            bones.extend(limb(*arm,chest,target))
            bones.append(target)
        bones.append(feet[1])
        return bones,(*fingers,hold),(float(digit),float(string),vibrate,glance*(1.-eye_contact(t+.10,9.7,6.2,3.1)*available))
