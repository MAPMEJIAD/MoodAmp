"""Audio-time score for local playback. Section names and voicings are estimates."""
from bisect import bisect_right
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
import tempfile
import time

import numpy as np
from scipy.signal import find_peaks

from .rhythm import WINDOW, RATE, FRET_POSITION, MIX_ROWS, STEM_ROWS, KIT
from .separation import CACHE

CENTER = WINDOW/(2*RATE)
VERSION = b"score-2.1.1:settings-1"


class ScoredGrid(tuple):
    """Preserve the three-item grid API for the kit, Doomer and diagnostics."""


@dataclass(frozen=True)
class MusicSection:
    start_time: float
    end_time: float
    section_type: str
    intensity: float
    confidence: float
    guitar_activity: float
    bass_activity: float
    drum_activity: float


@dataclass(frozen=True)
class Strike:
    time: float
    confidence: float
    fret: int
    string: int
    start: float
    ready: float
    technique: str
    power: float


def spans(mask):
    return [(float(a/50+CENTER),float(b/50+CENTER))
            for a,b in np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)]


def smooth(x):
    x = min(1.,max(0.,x))
    return x*x*(3.-2.*x)


def fingering(target, times, confidence):
    """Shortest path over equivalent grips on neighbouring strings.

    The detector supplies a compressed register, not exact MIDI. A string
    change trades two visual frets for less travel. Penalise rushed shifts.
    """
    if not len(times):
        return []
    fret = np.arange(1,11)
    string = np.clip(np.round((target[:,None]-fret)/2),-1,2)
    error = target[:,None]-fret-2*string
    cost = (.45+confidence[:,None])*error**2+.42*abs(string)
    travel = abs(fret[:,None]-fret)
    back = np.zeros(cost.shape,dtype=int)
    for i in range(1,len(times)):
        gap = times[i]-times[i-1]
        reach = min(9.,max(1.,(gap-.04)*37.))
        transition = (.13*travel+.25*(travel>0)+.36*abs(string[i-1,:,None]-string[i])
                      +2.*np.maximum(0.,travel-reach)**2)
        paths = cost[i-1,:,None]+transition
        back[i] = paths.argmin(0)
        cost[i] += paths.min(0)
    k = int(cost[-1].argmin())
    grips = []
    for i in reversed(range(len(times))):
        grips.append((int(k)+1,int(5-string[i,k])))
        k = back[i,k]
    grips.reverse()
    # Memorise non-overlapping repeated short phrases, including their rhythm.
    memory = {}
    i = 0
    while i+4<=len(times):
        gaps = np.diff(times[i:i+4])
        key = (*np.rint(target[i:i+4]),*np.rint(gaps/.05))
        if key in memory and (not i or abs(grips[i-1][0]-memory[key][0][0])<=max(1,35*(times[i]-times[i-1]))):
            grips[i:i+4] = memory[key]
            i += 4
        else:
            memory[key] = grips[i:i+4]
            i += 1
    return grips


def strikes(level):
    age = level[16]
    frames = np.flatnonzero((np.diff(age,prepend=np.inf)<0)&(age<.02))
    frames = frames[(level[14,frames]>.5)&(level[1,frames]>.035)]
    times = frames/50.+CENTER-age[frames]
    conf = level[17,frames].astype(float)
    # Centre of the 23-tap causal pitch window follows the attack by ~110 ms.
    target = np.clip(level[FRET_POSITION,np.minimum(frames+6,len(age)-1)],1,10)
    grips = fingering(target,times,conf)
    result = []
    for i,(t,(fret,string)) in enumerate(zip(times,grips)):
        gap = t-times[i-1] if i else 1.
        distance = abs(fret-grips[i-1][0]) if i else abs(fret-3)
        ready = t-min(.05,.24*gap)
        start = max(t-gap+.015,ready-min(.30,.105+.032*distance))
        j = frames[i]
        power = float(np.clip(.4*level[0,j]+.35*level[6,j]+.25*conf[i],0,1))
        interval = min(gap,times[i+1]-t if i+1<len(times) else 1.)
        technique = ('tremolo' if interval<.115 else 'lead' if target[i]>7 else
                     'alternate' if interval<.19 else 'palm' if interval<.32 and power>.64
                     else 'down' if interval<.38 else 'chord' if power>.67 else 'strum')
        result.append(Strike(float(t),float(conf[i]),fret,string,float(start),float(ready),technique,power))
    return result


@dataclass(frozen=True)
class InferredStroke:
    time: float
    technique: str
    power: float


def guitar_strokes(beats, level, notes):
    """Refine the picking hand only. Keep the ensemble and fret clocks intact."""
    if len(level)<STEM_ROWS or len(beats)<2:
        return rhythm_strokes(beats,level,notes)
    rms = level[MIX_ROWS]
    floor = max(.001, .075*float(np.percentile(rms,90)))
    # Positive log-energy changes at 50 Hz. Three samples = 60 ms,
    # including a guard against counting the same attack twice.
    env = np.log(rms+floor*.4)
    rise = np.diff(env,prepend=env[0])
    peaks,_ = find_peaks(rise,height=.063,prominence=.065,distance=3)
    peaks = peaks[(rms[peaks]>floor)&(level[14,peaks]>.5)&(level[1,peaks]>.035)]
    times = np.array([n.time for n in notes])
    # Match two beats of dynamics, sampled in musical time. A returning
    # phrase may support a weak peak, but never invent one during a rest.
    phase = np.arange(0,len(beats)-1,1/16)
    sample = (np.interp(phase,np.arange(len(beats)),beats)-CENTER)*50
    contour = np.interp(sample,np.arange(len(rise)),rise)
    repeat = np.zeros(len(contour),bool)
    def energy(x):
        return np.convolve(x,np.ones(32),mode='same')

    for lag in (64,128,256,512):
        if lag+32>len(contour):
            break
        a,b = contour[:-lag],contour[lag:]
        match = energy(a*b)>.72*np.sqrt(energy(a*a)*energy(b*b)+1e-8)
        repeat[lag:] |= match & (a>.10)
        repeat[:-lag] |= match & (b>.10)
    extra = []
    # Weaker attacks need corroboration from nearby repetitions. Compare
    # actual spacing, allowing one frame of timing jitter on either side.
    for i,j in enumerate(peaks):
        t = j/50.+CENTER
        k = times.searchsorted(t)
        if ((k and t-times[k-1]<.055) or (k<len(times) and times[k]-t<.055)):
            continue
        periodic = False
        for start in range(max(0,i-2),min(i+1,len(peaks)-2)):
            x,y,z = peaks[start:start+3]
            if z-x<=30 and abs((z-y)-(y-x))<=1:
                periodic = True
                break
        slot = sample.searchsorted(j)
        if rise[j]<.22 and not periodic and not repeat[max(0,slot-1):slot+1].any():
            continue
        # Reject a level fluctuation with no sustained guitar behind it.
        if j+2>=len(rms) or rms[j+1]<max(floor,.58*rms[j]):
            continue
        power = min(1.,.34+1.35*float(rise[j]))
        extra.append(InferredStroke(t,'down',power))

    events = sorted(notes+extra,key=lambda n:n.time)
    strokes = []
    rapid = np.diff([n.time for n in events])<.115
    runs = set()
    for start in np.flatnonzero(rapid[1:] & rapid[:-1]):
        runs.update((start,start+1,start+2))
    for i,n in enumerate(events):
        before = n.time-events[i-1].time if i else 1.
        after = events[i+1].time-n.time if i+1<len(events) else 1.
        gap = min(before,after)
        j = max(0,round((n.time-CENTER)*50))
        # Measure decay before the next pick, never across it.
        end = min(len(rms),j+8,j+round(after*50)-1)
        muted = (end-j>=4 and rms[j:j+2].max()>floor and
                 rms[end-2:end].mean()<.53*rms[j:j+2].max())
        if i in runs:
            technique = 'tremolo'
        elif n.technique=='lead':
            technique = 'lead'
        elif muted and after<.46:
            technique = 'palm'
        elif gap<.19:
            technique = 'alternate'
        elif isinstance(n,InferredStroke) or n.technique=='palm':
            technique = 'down'
        else:
            technique = n.technique
        strokes.append(replace(n,technique=technique) if technique!=n.technique else n)
    return rhythm_strokes(beats,level,strokes)


def rhythm_strokes(beats,level,notes):
    """Fill holes in distorted rhythm parts without changing ensemble cues.

    Secondary gestures are visual estimates only. Require repeated changes
    in the guitar register, not just distortion, drums or a ringing chord.
    """
    if not notes or len(beats)<2:
        return notes
    times = [n.time for n in notes]
    register = level[FRET_POSITION]
    # The pitch curve trails the onset by 110 ms. Compare successive
    # eighth notes, with one extra subdivision on either side for context.
    slots = np.sort(np.r_[beats[:-1],(beats[1:]+beats[:-1])*.5])
    frames = np.rint((slots-CENTER)*50).astype(int)
    extra = []
    for k,t in enumerate(slots):
        j = frames[k]
        if j<0 or j+9>=len(register) or level[6,j]<.55 or level[9,j]<.45:
            continue
        i = bisect_right(times,t)
        if not i or t-times[i-1]<.155:
            continue
        end = times[i] if i<len(times) else len(register)/50.
        if end-times[i-1]<.71 or end-t<.155 or (extra and t-extra[-1].time<.155):
            continue
        window = level[:,max(0,j-4):j+6]
        if window[14].min()<.5 or window[1].min()<.1 or window[17].mean()<.36:
            continue
        if len(level)>=STEM_ROWS and window[MIX_ROWS].mean()<.001:
            continue
        width = min(23,max(8,round((beats[k//2+1]-beats[k//2])*25)))
        center = j+6
        region = register[max(0,center-2*width):center+2*width]
        # A single slide or vibrato must not trigger a stream of strokes.
        changes = np.diff(region)
        if (np.ptp(region)<1.55 or changes.clip(min=0).sum()<1. or
                -changes.clip(max=0).sum()<1.):
            continue
        if np.ptp(register[center-width//2:center+width//2+1])<.45:
            continue
        power = min(1.,.52+.44*float(level[6,j]))
        extra.append(InferredStroke(float(t),'down' if width<16 else 'strum',power))
    return sorted(notes+extra,key=lambda n:n.time) if extra else notes


def structure(grid, drums):
    beats,offset,l = grid
    duration = l.shape[1]/50.+CENTER
    # Compare two-bar fingerprints: register contour, rhythmic density,
    # distortion, guitar presence and (when separated) vocal activity.
    boundaries = list(beats[offset::8])
    if not boundaries or boundaries[0]>.4:
        boundaries.insert(0,0.)
    boundaries[0] = 0.
    cuts = sorted(set([0]+[int((t-CENTER)*50) for t in boundaries[1:] if t<duration]+[l.shape[1]]))
    meters = len(l)>=STEM_ROWS
    voice = l[MIX_ROWS+3] if meters else np.zeros_like(l[0])
    bass = l[MIX_ROWS+2] if meters else l[5]
    voice = np.clip(voice/max(.0001,np.percentile(voice,90)),0,1)
    bass = np.clip(bass/max(.0001,np.percentile(bass,90)),0,1)
    signature, stats = [],[]
    for a,b in zip(cuts,cuts[1:]):
        if b<=a: continue
        j = np.linspace(a,b-1,16).astype(int)
        x = l[:,a:b]
        signature.append(np.r_[l[FRET_POSITION,j]/8,l[14,j],l[9,j],np.minimum(1,l[7,j]/6),voice[j]])
        stats.append((a,b,float(x[0].mean()),float(x[14].mean()),float(bass[a:b].mean()),
                      min(1.,float(np.count_nonzero(drums[a:b])*12/(b-a))),float(voice[a:b].mean())))
    sections = []
    signatures = np.array(signature)
    for i,(a,b,energy,guitar,low,kit,vocal) in enumerate(stats):
        x = l[:,a:b]
        dist = np.abs(signatures-signature[i]).mean(1)
        repeated = ((dist<.115)&(abs(np.arange(len(dist))-i)>=3))
        # A continuous ostinato alone is not a returning chorus.
        returns = any(np.max(dist[min(i,k):max(i,k)])>.16 for k in np.flatnonzero(repeated))
        high = x[FRET_POSITION].mean()>5.5 and np.ptp(x[FRET_POSITION])>=2
        name,certainty = 'Куплет',.48
        if x[1].mean()<.1: name,certainty = 'Пауза',.92
        elif x[22].max()>.65: name,certainty = 'Брейкдаун',.77
        elif high and guitar>.65 and vocal<.16: name,certainty = 'Соло',.59
        elif returns and guitar>.52 and kit>.16 and (vocal>.19 if meters else energy>.65):
            name,certainty = 'Припев',.73 if meters else .52
        elif i==0: name,certainty = 'Вступление',.74
        elif meters and vocal<.07 and guitar>.45: name,certainty = 'Инструментал',.69
        elif x[4].mean()>=2.9 and guitar>.55: name,certainty = 'Рифф',.65
        elif .45<i/len(stats)<.86 and not repeated.any() and dist[i-1]>.19:
            name,certainty = 'Бридж',.41
        start = a/50.+CENTER if a else 0.
        end = b/50.+CENTER
        if sections and sections[-1].section_type==name:
            old = sections.pop()
            w = (start-old.start_time)/(end-old.start_time)
            energy,guitar,low,kit = [u*w+v*(1-w) for u,v in zip(
                (old.intensity,old.guitar_activity,old.bass_activity,old.drum_activity),
                (energy,guitar,low,kit))]
            start = old.start_time
        sections.append(MusicSection(start,end,name,energy,certainty,guitar,low,kit))
    return sections


class SongTimeline:
    def __init__(self,grid,notes,sections):
        self.detected_ms = self.build_ms = 0.
        self.beats,offset,l = grid
        self.duration = l.shape[1]/50.+CENTER
        self.downbeats = self.beats[offset::4]
        self.downbeats = self.downbeats[self.downbeats<l.shape[1]/50.]
        self.tempo_map = 60./np.maximum(.001,np.diff(self.beats))
        self.energy_curve = l[0]
        self.pauses = spans(l[1]<.04)
        self.guitar_events = notes
        self.times = [n.time for n in notes]
        self.strokes = guitar_strokes(self.beats,l,notes)
        self.stroke_times = [n.time for n in self.strokes]
        self.directions = []
        for i,n in enumerate(self.strokes):
            alternate = i and n.technique in ('alternate','tremolo','lead') and n.time-self.stroke_times[i-1]<.24
            self.directions.append(-self.directions[-1] if alternate else 1.)
        self.guitar_spans = spans(l[14]>.5)
        self.stops = [b for a,b in self.guitar_spans]
        self.drum_events = np.flatnonzero(np.max(l[KIT],axis=0)>0)/50.+CENTER
        self.bass_events = ()
        self.sections = sections
        self.transitions = [s.start_time for s in sections]
        self.accents = []
        # Mark the most energetic full bar separately from the semantic label.
        self.climax = None
        if len(self.downbeats)>1:
            bar_power = [float(np.mean(l[0,int(a*50):max(int(a*50)+1,int(b*50))]))
                         for a,b in zip(self.downbeats,self.downbeats[1:])]
            self.climax = float(self.downbeats[np.argmax(bar_power)])
        self.moves = [n.time for i,n in enumerate(notes) if i and abs(n.fret-notes[i-1].fret)>=3]
        for s in sections[1:]:
            if s.section_type not in ('Припев','Брейкдаун','Рифф') or s.confidence<.60:
                continue
            j = bisect_right(self.times,s.start_time-.35)
            for hit in self.times[j:j+5]:
                if hit>s.start_time+.38: break
                d = np.searchsorted(self.drum_events,hit-.03)
                if d<len(self.drum_events) and abs(self.drum_events[d]-hit)<=.03:
                    self.accents.append(hit)
                    break

    def shared_attacks(self,lanes):
        """Use played hits, since hand assignment can discard a detected hit."""
        played = sorted(t for lane in lanes for t in lane.times)
        pairs = []
        for hit in self.accents:
            i = bisect_right(played,hit)
            nearby = played[max(0,i-1):i+1]
            if nearby:
                drum = min(nearby,key=lambda t:abs(t-hit))
                if abs(drum-hit)<=.030001:
                    pairs.append((hit,drum))
        return pairs

    def section(self,t):
        return max(0,bisect_right(self.transitions,t)-1)

    def stroke(self,t):
        """One asymmetric stroke envelope per onset. Return clear of the strings."""
        i = bisect_right(self.stroke_times,t)
        notes = self.strokes
        arm = wrist = mute = clearance = 0.
        for k in (i-1,i):
            if k<0 or k>=len(notes): continue
            n = notes[k]
            dt = t-n.time
            fast = n.technique in ('alternate','tremolo','lead')
            before = n.time-notes[k-1].time if k else 2.
            after = notes[k+1].time-n.time if k+1<len(notes) else 2.
            wind = .20 if n.technique=='chord' else .115
            if isinstance(n,InferredStroke):
                wind = min(.19,.48*before)
            lead = min(wind,.95*before)
            tail = min(.26 if not fast else .14,.95*after)
            if 0.<dt<after and after<.44 and k+1<len(notes) and self.directions[k]==self.directions[k+1]:
                clearance = smooth((dt/after-.20)/.25)*(1.-smooth((dt/after-.55)/.27))
            if not -lead<=dt<=tail: continue
            sign = self.directions[k]
            amp = (.54+.46*n.power)*{'lead':.58,'alternate':.74,'tremolo':.48,
                                      'palm':.70,'chord':1.12,'strum':1.05}.get(n.technique,1.)
            u = abs(dt)/(lead if dt<0 else tail)
            # Peak speed, not zero velocity, at the string crossing.
            snap = math.sin(math.pi*.5*min(1.,u/(.40 if dt<0 else .30)))
            snap *= 1.-smooth((u-.41)/.59)
            wrist += sign*amp*snap*(-1 if dt<0 else 1)
            v = dt/(lead if dt<0 else tail)
            arm += sign*amp*(.31 if fast else .86)*math.sin(math.pi*(v+.12))*(1.-smooth(abs(v)))
            if n.technique=='palm':
                mute = max(mute,.7*(1.-smooth(u)))
        # Between rapid opposite picks the wrist follows one continuous
        # half-wave. Zero displacement at both string contacts.
        if 0<i<len(notes) and self.directions[i-1]!=self.directions[i]:
            a,b = notes[i-1],notes[i]
            gap = b.time-a.time
            if gap<.19 and b.technique in ('alternate','tremolo'):
                u = (t-a.time)/gap
                amp = (.30+.18*(a.power+b.power))*(.78 if gap<.115 else 1.)
                wrist = self.directions[i-1]*amp*math.sin(math.pi*u)
                arm *= .45
        # The presence detector includes a 270 ms release latch.
        j = bisect_right(self.stops,t-.19)
        if i and j<len(self.stops) and self.guitar_spans[j][0]<=self.stroke_times[i-1]:
            elapsed = t-(self.stops[j]-.25)
            mute = max(mute,smooth((elapsed+.065)/.065)*(1.-smooth((elapsed-.12)/.30)))
        # Compensate the forearm lead only around contact. The pickup axis
        # drops 12.85 mm per unit of arm travel in the GLB bind space.
        near = min((abs(t-self.stroke_times[k]) for k in (i-1,i) if 0<=k<len(notes)),default=1.)
        arm *= .14+.86*smooth(near/.038)
        return arm,wrist,mute,clearance

    def diagnostic(self,t,audio,frame_error):
        i = self.section(t)
        s = self.sections[i]
        nxt = self.sections[i+1] if i+1<len(self.sections) else None
        b = bisect_right(self.beats,t)
        j = bisect_right(self.stroke_times,t+.04)
        pick = '—'
        if j<len(self.strokes):
            event = self.strokes[j]
            source = ('восстановленный штрих' if isinstance(event,InferredStroke)
                      else f'готова {event.ready:.3f}')
            pick = f'{event.time:.3f} с · {source} · {event.technique}'
        residual = '—' if frame_error is None else f'{frame_error:+.0f} мс'
        prev = f'{self.beats[b-1]:.3f}' if b else '—'
        future = f'{self.beats[b]:.3f}' if b<len(self.beats) else '—'
        return (f'\n2.1 · Аудио {audio:.3f} / карта {t:.3f} с · Δ {(t-audio)*1000:+.0f} мс'
                f'\n{s.section_type} {s.confidence:.0%} → {nxt.section_type if nxt else "Конец"} через {s.end_time-t:.2f} с'
                f'\nДоли {prev} → {future} · анализ {self.detected_ms:.0f} / план {self.build_ms:.0f} мс'
                f'\nАтака / контакт (план) {pick}\nПервый кадр после атаки {residual}')

    def hands(self,t):
        """Absolute-time, stateless interpolation, including seeks mid-slide."""
        notes = self.guitar_events
        i = bisect_right(self.times,t)
        if not notes: return None
        last = notes[max(0,i-1)]
        nxt = notes[min(i,len(notes)-1)]
        prev = last.fret if i else 3.
        u = smooth((t-nxt.start)/max(.001,nxt.ready-nxt.start))
        shift = abs(nxt.fret-prev)
        lift = math.sin(math.pi*u)*min(1.,shift*.5)
        return prev+(nxt.fret-prev)*u,lift,last,nxt,u

    def cue(self,t):
        i = self.section(t)
        if i+1>=len(self.sections): return 0.
        nxt = self.sections[i+1]
        if nxt.section_type not in ('Припев','Брейкдаун','Соло','Рифф'): return 0.
        j = min(len(self.tempo_map)-1,bisect_right(self.beats,t))
        lead = min(1.6,90./self.tempo_map[j])
        return math.sin(math.pi*smooth(1.-(nxt.start_time-t)/lead))*nxt.confidence

    def gaze(self,t,hand,right,freedom,band,bass,period,duration):
        """Use one fixation through a run of shifts. Eyes precede neck rotation."""
        i = self.section(t)
        end = self.duration
        def weight(start,stop,delay,width):
            return smooth((t-start-delay)/width)*(1.-smooth((t-stop-delay)/width))
        def towards(p):
            x = p.x()+.04
            yaw = math.degrees(math.atan2(x,max(.25,-p.y()+.12)))
            return min(32.,max(-20.,yaw*.68)),min(30.,max(12.,(1.45-p.z())*52))
        # Fixed points are in stage angles. Only the hands need new world
        # positions at each frame. Blend even across section boundaries.
        cues = []
        bar = bisect_right(self.downbeats,t)-1
        if bar>=0:
            tempo = self.tempo_map[min(len(self.tempo_map)-1,bisect_right(self.beats,t))]
            duration = max(.65,duration*60./tempo)
            anchor = bar-bar%max(1,int(period))
            at = self.downbeats[anchor]
            if at+1.1<t<at+duration+2. and self.guitar_events:
                cues.append((at+1.1,at+1.1+duration,towards(hand)))
        for s in self.sections[max(0,i-1):i+2]:
            a,b = s.start_time,s.end_time
            if s.section_type=='Соло':
                cues.append((a-.55,b-.3,towards(hand)))
            elif s.section_type=='Брейкдаун':
                cues.append((a-.25,min(b,a+1.8),(3.,13.)))
            elif s.section_type in ('Пауза','Бридж','Инструментал'):
                point = (-29.,-3.) if band and bass else (-19.,-4.) if band else (14.,-5.)
                cues.append((a,min(a+2.2,b),point))
            elif s.section_type=='Куплет' and b-a>5.:
                cues.append((a+1.,a+2.6,(15.,-6.)))
        k = bisect_right(self.stops,t-1.6)
        if k<len(self.stops) and self.stops[k]-self.guitar_spans[k][0]>3.:
            cues.append((self.stops[k]-.72,self.stops[k]+.32,towards(right)))
        k = bisect_right(self.moves,t-1.8)
        for hit in self.moves[k:k+8]:
            if hit>t+.52: break
            cues.append((hit-.52,hit+1.05,towards(hand)))
        for s in self.sections[i:i+2]:
            if s.section_type in ('Припев','Вступление'):
                cues.append((s.start_time-.52,s.start_time+1.55,(0.,-8.)))
        cues.append((end-1.7,end,(0.,-8.)))
        def follow(delay,width):
            yaw,pitch = 0.,-8.
            for start,stop,(x,y) in cues:
                w = weight(start,stop,delay,width)
                yaw += (x-yaw)*w
                pitch += (y-pitch)*w
            return yaw,pitch
        yaw,pitch = follow(.105,.38)
        x,y = follow(0.,.10)
        blink = math.sin(math.pi*smooth(((t+.7+.25*math.sin(t*.53))%4.73)/.19))**2
        k = bisect_right(self.times,t)
        if k and (k==len(self.times) or self.times[k]-self.times[k-1]>1.45):
            at = self.times[k-1]
            j = bisect_right(self.stops,at)
            if j<len(self.stops) and self.stops[j]>at+1.5:
                blink = max(blink,.78*weight(at+.48,at+.95,0.,.30))
        return (yaw*freedom,pitch*freedom,(.00030*(x+.48*(x-yaw))+.00038*math.sin(2.7*t))*freedom,
                -.00023*(y+8)*freedom,blink)


def score(grid,cancel):
    """Cache by analysis content so edits, stem upgrades and settings invalidate it."""
    beats,offset,l = grid
    if cancel.is_set() or len(l)<=FRET_POSITION or len(beats)<2 or not l.shape[1]:
        return grid
    start = time.monotonic()
    key = hashlib.sha256(VERSION+bytes([int(offset)]))
    for arr in (beats,l):
        key.update(np.ascontiguousarray(arr))
    folder = CACHE/'scores'
    path = folder/(key.hexdigest()+'.json')
    try:
        data = json.loads(path.read_text(encoding='utf8'))
        notes = [Strike(*n) for n in data['notes']]
        sections = [MusicSection(*s) for s in data['sections']]
    except (OSError,ValueError,TypeError,KeyError):
        notes = strikes(l)
        if cancel.is_set(): return grid
        sections = structure(grid,np.max(l[KIT],axis=0))
        if cancel.is_set(): return grid
        try:
            folder.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                part = os.path.join(tmp,'score.json')
                with open(part,'w',encoding='utf8') as out:
                    json.dump(dict(notes=[list(vars(n).values()) for n in notes],
                                   sections=[list(vars(s).values()) for s in sections]),out)
                os.replace(part,path)
        except OSError:
            pass
    result = ScoredGrid(grid)
    result.timeline = SongTimeline(grid,notes,sections)
    result.timeline.build_ms = (time.monotonic()-start)*1000
    return result
