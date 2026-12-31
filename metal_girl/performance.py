"""Independent fretting and attention layers. All distances in metres."""
import math
import bisect
from PySide6.QtGui import QMatrix4x4 as Matrix, QVector3D as V

# Root position, then index through little finger (relative fret, string 1..6).
# A negative string is a hovering finger. 0 indicates a straight index barre.
SHAPES = {
    'E5': (1,(1,5),(1,4),(1,-3),(1,-2)),
    'F5': (1,(0,6),(1,-4),(2,5),(2,4)),
    'G5': (3,(0,6),(1,-4),(2,5),(2,4)),
    'A5': (5,(0,6),(1,-4),(2,5),(2,4)),
    'Em': (1,(0,-3),(1,5),(1,4),(2,-2)),
    'Am': (1,(0,2),(1,4),(1,3),(2,-1)),
    'E': (1,(0,3),(1,5),(1,4),(2,-2)),
    'A': (2,(0,4),(0,3),(0,2),(1,-1)),
    **{f'Barre {n}': (n,(0,0),(1,3),(2,5),(2,4)) for n in (1,3,5)},
    **{f'Rest {n}': (n,(0,-4),(1,-3),(2,-2),(2,-1)) for n in (1,3,5)}
}
# Rest basis from TELEP_col. X crosses strings, Y points toward the nut.
BASIS = Matrix(.4698,.8113,-.3480,-.196, -.4476,-.1209,-.8860,-.1724,
               -.7609,.5720,.3063,.7604, 0,0,0,1)
INV = BASIS.inverted()[0]
FRETS = (.655,.616,.577,.541,.506,.472,.440,.410)
PADS = ((.0038,.5233,.0141),(.0052,.4998,.0329),(.0005,.4743,.0228),(-.0055,.4521,.017))


def smooth(x):
    x = min(1.,max(0.,x))
    return x*x*(3-2*x)


def fret(n):
    return FRETS[n]+.006


def shape(name):
    root, *digits = SHAPES[name]
    shift = fret(root)-.525
    params = [shift, (root-3)*1.8]
    for i, (delta,string) in enumerate(digits):
        # Keep adjacent fingertips staggered on a shared fret.
        x = -.017 if not string else (3.5-abs(string))*.0053
        y = fret(root+delta)-.004*i
        # The index pad extends farther below its anchor, especially on a barre.
        pad_depth = .005
        if i == 0:
            pad_depth = .010 if string == 0 else .008
        z = .019-.017*y+pad_depth if string>=0 else .026
        params.extend((x, y, z, 17 if not string else (-9 if string<0 else 0)))
    return params


class Fretting:
    grip = tuple(shape('G5'))

    def __init__(self):
        self.name = 'Покой'
        self.params = shape('Rest 3')
        self.position = None
        self.lift = 0.
        self.releases = None

    def follow(self, position, lift):
        """One neutral grip sliding over the neck, independent of chord names."""
        self.position = min(10.,max(1.,position))
        self.name = f'Лад ≈ {round(self.position)}'
        self.lift = min(1.,max(0.,lift))
        # Keep the existing finger controls. Relax the grip during a slide.
        self.params = self.grip
        self.releases = None

    def voice(self,previous,nxt,u):
        def form(note):
            if note.technique in ('lead','tremolo'):
                return shape('Am' if note.string<=4 else 'Em')
            return shape('A' if note.string<=4 else 'G5')
        a,b = form(previous),form(nxt)
        self.params = list(a)
        self.releases = []
        for i in range(4):
            k = 2+4*i
            v = smooth((u-.045*i)/.86)
            held = previous.fret==nxt.fret and a[k]==b[k] and a[k+3]==b[k+3]
            self.releases.append(0. if held else math.sin(math.pi*v)*(.4+.6*self.lift))
            for j in (k,k+3):
                self.params[j] += (b[j]-a[j])*v

    def matrices(self, guitar):
        shift,angle,*digits = self.params
        base = guitar * BASIS
        palm = Matrix()
        palm.translate(0.,shift,0.)
        palm.translate(.034,.49,0.)
        palm.rotate(angle+4*self.lift,1.,0.,0.)
        palm.translate(-.034,-.49,0.)
        result = [base*palm*INV]
        for i,pad in enumerate(PADS):
            x,y,z,curl = digits[4*i:4*i+4]
            # Limit lateral reach and leave the pad just above the fretboard.
            y = pad[1]+shift+max(-.024,min(.024,y-pad[1]-shift))
            finger = Matrix()
            finger.translate(x,y,z+.012*self.lift)
            finger.rotate(curl+12*self.lift,0.,1.,0.)
            finger.translate(*(-a for a in pad))
            result.append(base*finger*INV)
        thumb = Matrix(palm)
        thumb.translate(.004*self.lift,-.09*shift,-.002*self.lift)
        result.append(base*thumb*INV)
        return result


def attention(phase, seconds, period, duration, freedom, hand):
    t = phase % (4*period)
    def look(delay):
        s = t-min(2.,(4*period-duration-.99)*.5)-delay
        return smooth(s/.58)*(1-smooth((s-duration)/.76))*freedom
    eyes, head = look(0), look(.24)
    yaw = math.degrees(math.atan2(hand.x()+.12,max(.22,-hand.y()+.05)))
    pitch = math.degrees(math.atan2(1.34-hand.z(),max(.25,hand.x()+.12)))
    blink = math.sin(math.pi*smooth(((seconds+.7)%4.73)/.19))**2
    return (head*min(28,yaw*.63)+freedom*1.3*math.sin(seconds*1.41),
            head*min(17,max(2,pitch*.58))-freedom*8,
            eyes*.009+freedom*.001*math.sin(seconds*2.7), -.006*eyes, blink)


class ChestSpring:
    """Small elastic offsets in torso space, in metres. Only driven by motion."""
    anchor = V(-.044,-.026,1.26)
    axes = (V(0.,1.,0.),V(0.,0.,1.))

    def __init__(self):
        self.previous = None
        self.speed = V()
        self.offset = (0.,0.)
        self.velocity = (0.,0.)

    def update(self,torso,dt,seek=False):
        if dt <= 0.:
            return
        position = torso.map(self.anchor)
        axes = [torso.mapVector(axis) for axis in self.axes]
        # The authored mesh already includes the upright gravity load.
        rest = (-.005*axes[0].z(),.005*(1.-axes[1].z()))
        if seek or self.previous is None or dt>.10:
            self.offset = rest
            self.velocity = (0.,0.)
            self.speed = V()
        else:
            speed = (position-self.previous)/dt
            impulse = self.speed-speed
            self.speed = speed
            count = math.ceil(dt/.005)
            tick = dt/count
            result = []
            for axis,x,v,goal in zip(axes,self.offset,self.velocity,rest):
                # Attenuate fast changes of direction. Substeps keep the
                # damped spring stable even when the frame rate drops.
                v += .17*V.dotProduct(axis,impulse)
                for _ in range(count):
                    v += tick*(640.*(goal-x)-26.*v)
                    x += tick*v
                    if abs(x)>.009:
                        x = math.copysign(.009,x)
                        v = 0.
                result.append((x,v))
            self.offset,self.velocity = zip(*result)
        self.previous = position


class DeepMotion:
    """Absolute beat boundaries keep the pose seekable. Latch the ascent once."""
    down, up = 2., 12.
    minimum, maximum = 2., 8.
    amplitude, frequency, rock, sensitivity = 20., 2., 5., 1.

    def __init__(self):
        self.frame_delay = 0.
        self.phrase_starts = frozenset()
        self.transients = []
        self.plan_kicks([])
        self.reset()

    def reset(self):
        self.cycles = []
        self.state = 'NORMAL'
        self.riff = False
        self.entry = self.down
        self.start = self.rise = self.end = -math.inf
        self.reason = ''
        self.cancelled = False
        self.weak = None

    def plan_kicks(self, candidates):
        self._grid = None
        self.anchors = [(float(sec)+self.frame_delay, float(strength)*self.sensitivity)
                        for sec,strength in candidates if strength*self.sensitivity >= 1.1]
        self.kicks = []
        for sec, strength in candidates:
            if strength*self.sensitivity >= 1.1 and (
                    not self.kicks or sec-self.kicks[-1] >= 1/self.frequency):
                self.kicks.append(sec)

    def kick_correction(self, expected, period):
        j = bisect.bisect_left(self.kicks,expected)
        nearby = self.kicks[max(0,j-1):j+1]
        kick = min(nearby,key=lambda t:abs(t-expected),default=expected)
        error = kick-expected
        return .2*error if abs(error)<=.30*period else 0.

    def _align(self, beats):
        """Trust consistent small shifts, not syncopation or a lone fill."""
        self._grid = beats
        marks = list(map(float,beats))
        offsets = []
        for i,t in enumerate(marks):
            left = t-marks[i-1] if i else marks[1]-t
            right = marks[i+1]-t if i+1<len(marks) else left
            window = .18*min(left,right)
            a = bisect.bisect_left(self.anchors,(t-window,))
            b = bisect.bisect_right(self.anchors,(t+window,math.inf))
            if a < b:
                k,_ = max(self.anchors[a:b],key=lambda item:
                          min(4.,item[1])/(1+2*abs(item[0]-t)/window))
                offsets.append((k-t,True))
            else:
                j = bisect.bisect_left(self.transients,t)
                snap = min(self.transients[max(0,j-1):j+1],key=lambda x:abs(x-t),default=None)
                offsets.append((snap-t,False) if snap is not None and abs(snap-t)<.7*window else None)
        self.markers = marks
        for i,entry in enumerate(offsets):
            if entry is None:
                continue
            delta,kick = entry
            support = [other for other in offsets[max(0,i-3):i+4]
                       if other and abs(other[0]-delta) <= .032]
            if len(support)>=3 and any(other[1] for other in support):
                pull = .84 if kick else .48
            else:
                pull = .2 if kick else 0.
            self.markers[i] += pull*delta

    def groove(self, pos, beats, offset):
        if self._grid is not beats:
            self._align(beats)
        i = min(len(beats)-2, max(0,bisect.bisect_right(self.markers,pos)-1))
        a,b = self.markers[i:i+2]
        return i-offset+(pos-a)/(b-a)

    def wave(self, pos, beats, first):
        # A cycle starts at the bottom of the descent. Commit each next
        # endpoint once so a kick or a control change cannot restart a nod.
        if not self.cycles:
            self.cycles = [float(beats[first])]
            self.period = None
        if pos <= self.cycles[0]:
            return 1.
        while self.cycles[-1] < pos:
            start = self.cycles[-1]
            i = bisect.bisect_left(beats,start)
            lo,hi = max(0,i-2),min(len(beats)-1,i+2)
            target = float(beats[hi]-beats[lo])/(hi-lo) if hi > lo else 1.
            k = bisect.bisect_left(self.kicks,start-1.6)
            if k == len(self.kicks) or self.kicks[k] > start+1.6:
                target = 1.
            if self.period is None:
                self.period = target
            self.period += .25*(target-self.period)
            period = max(1/self.frequency,self.period)
            expected = start+period
            correction = self.kick_correction(expected,period)
            self.cycles.append(start+max(1/self.frequency,period+correction))
        j = bisect.bisect_left(self.cycles,pos)
        a,b = self.cycles[j-1:j+1]
        return math.cos(math.tau*(pos-a)/(b-a))

    def update(self, beat, windows, playing, strong, seek, riff_starts=(), drops=()):
        if seek:
            self.reset()
        if self.state != 'NORMAL' and beat >= self.end+3:
            self.state = 'NORMAL'
        if self.state == 'NORMAL':
            for start, stop in windows:
                riff = start in riff_starts
                # A new group may begin just after the previous ascent, while
                # the six-beat cooldown still applies. Keep the next separately
                # confirmed four-bar phrase eligible, without reopening a hold.
                if (not riff and self.end <= start < self.end+6
                        and start+16 < stop and start+16 in self.phrase_starts):
                    start += 16
                # Finish the ascent and recovery first. A different phrase
                # that arrived during them can still use its next full bar.
                # Never replay the tail of the phrase we just completed.
                if not riff and self.end-self.up <= start < self.end:
                    start += 4*math.ceil((self.end+6-start)/4)
                if beat < start-3 or start < self.end+6:
                    continue
                entry = 1. if riff else self.down
                if seek:
                    # Reconstruct the cooldown as well as the actual ascent.
                    # The torso may still be rising after the riff has ended.
                    if stop-start < entry+4*self.minimum:
                        continue
                    end = min(stop,start+entry+4*self.maximum)+self.up
                    if beat >= end+3:
                        self.end = end
                        continue
                else:
                    if beat >= stop or (not playing and not riff and start not in drops):
                        continue
                    # A late analysis must not jump straight into a fold.
                    if beat > start-2.85:
                        start += 4*math.ceil((beat+3-start)/4)
                    if stop-start < entry+4*self.minimum:
                        continue
                self.start = start
                self.entry, self.riff = entry, riff
                self.cycles = []
                self.cancelled = False
                self.rise = min(stop,start+entry+4*self.maximum)
                self.reason = 'конец риффа' if self.rise == stop else 'лимит удержания'
                self.end = self.rise+self.up
                self.weak = None
                self.state = 'PREPARE'
                break
        if self.state == 'NORMAL':
            return
        if beat < self.start:
            self.state = 'PREPARE'
        elif self.state == 'PREPARE' and not playing and not seek and not self.riff and self.start not in drops:
            self.cancelled = True
            self.rise, self.end = beat-self.up, beat
            self.reason = 'гитара стихла до наклона'
            self.state = 'RECOVERY'
        elif not self.cancelled and beat < self.start+self.entry:
            self.state = 'DESCEND'
        else:
            # Repeated phrases were checked against the surrounding bars,
            # including silence. Don't reclassify them on a single frame.
            if beat < self.rise and not self.riff:
                if playing and strong:
                    self.weak = None
                elif self.weak is None:
                    self.weak = beat
                elif beat-self.weak >= .75 and beat >= self.start+self.entry+4*self.minimum:
                    self.reason = 'рифф ослаб' if playing else 'гитара стихла'
                    self.rise, self.end = beat, beat+self.up
            self.state = ('BENT_HEADBANG' if beat < self.rise else
                          'ASCEND' if beat < self.end else 'RECOVERY')
