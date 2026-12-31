"""Seekable performance envelopes for the concert drummer."""
from bisect import bisect_right
from math import cos, exp, pi, sin, tanh, tau

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .rhythm import RATE, WINDOW


def smooth(t):
    t = min(1., max(0., t))
    return t*t*(3.-2.*t)


def riff_landings(grid, candidates, hands, feet):
    """Match phrase boundaries to played accents, including off-grid pickups."""
    beats, _, levels = grid
    if not candidates or len(beats)<2:
        return []
    delay = WINDOW/(2*RATE)
    guitar = levels[14] > .5
    entrances = np.flatnonzero(np.diff(guitar.astype(int), prepend=0)>0)/50+delay
    # Prefer a kick or a crash to the last snare in a pickup roll.
    played = {}
    for lane in hands+feet:
        for t,(name,power) in zip(lane.times,lane.events):
            if name=='hat':
                continue
            weight = 1. if name in ('','crash') else .65
            played[t] = max(played.get(t,0.),weight*(.65+.35*power))
    times = sorted(played)
    result = []
    for boundary in sorted(candidates):
        j = min(len(beats)-1,max(1,int(np.searchsorted(beats,boundary))))
        period = min(.8,max(.32,beats[j]-beats[j-1]))
        left, right = boundary-2*period, boundary+1.5*period
        around = entrances[bisect_right(entrances,left):bisect_right(entrances,right)]
        target = min(around,key=lambda t:abs(t-boundary),default=boundary)
        options = []
        for t in times[bisect_right(times,left):bisect_right(times,right)]:
            k = max(0,round((t-delay)*50))
            after = levels[:,k:k+round(period*50)]
            if not after.shape[1] or after[14].mean()<.5:
                continue
            if (after[4]>=3).mean()<.5 and after[22].max()<.5:
                continue
            score = played[t]-abs(t-target)/period
            if score>.05:
                options.append((score,t))
        if options:
            hit = max(options)[1]
            if not result or hit-result[-1] >= 5.:
                result.append(hit)
    return result


def pulse(dt, rise, fall):
    return smooth(1.-abs(dt)/(rise if dt<0. else fall))


class Performance:
    """The hands keep every hit. The head follows only spaced accents."""
    modes = ('Idle', 'Normal', 'Heavy', 'Extreme')

    def __init__(self, grid, hands, feet, candidates=(), drops=()):
        self.drive = None
        self.drops = frozenset(drops)
        self.landings = []
        self.bangs = []
        self.depth = []
        self.times = []
        self.power = []
        if grid is None:
            return
        normal = riff_landings(grid,candidates,hands,feet)
        # One shared gesture even when the section label lags by a bar.
        self.landings = sorted(self.drops.union(
            t for t in normal if all(abs(t-hit)>=4. for hit in self.drops)))
        beats,offset,levels = grid
        n = levels.shape[1]
        attacks = np.zeros(n)
        accents = np.zeros(n)
        for lane in hands+feet:
            for i,(t,(name,strength)) in enumerate(zip(lane.times,lane.events)):
                j = round((t-WINDOW/(2*RATE))*50)
                if name=='hat':
                    attacks[j] = max(attacks[j],.25*strength)
                    continue
                power = strength*(.62 if name in ('','ride') else 1.)
                attacks[j] = max(attacks[j],power)
                bonus = .33*(name=='crash') + .55*lane.windups.get(i,0.)
                if i in lane.rolls:
                    bonus += .68 if i-1 not in lane.rolls else .35
                accents[j] = max(accents[j],power+bonus)
        # Evaluate density per local beat and smooth the boundaries of phrases.
        intervals = np.diff(beats)
        bpm_scale = np.interp(np.arange(n)/50,beats[:-1],intervals) if len(intervals) else .5
        density = gaussian_filter1d(attacks,13)*50*np.clip(bpm_scale,.32,.78)
        presence = maximum_filter1d(attacks,35)
        score = (.80*(presence>0)+.46*np.minimum(density,2.4)
                 +.42*(levels[4]>=3)*presence+.95*np.maximum(0,maximum_filter1d(accents,29)-.62))
        self.drive = gaussian_filter1d(np.clip(score,0.,3.),7)
        # Prefer an accented downbeat to nearby subdivisions. No phase resets
        # on ghost notes or double kicks, even in a very dense roll.
        for beat in beats[offset::4]:
            j = round(beat*50)
            accents[max(0,j-3):j+3] *= 1.18
        events = np.flatnonzero(accents>.44)
        occupied = np.zeros(n,bool)
        keep = []
        for j in events[np.argsort(-accents[events],kind='stable')]:
            if not occupied[j]:
                keep.append(j)
                occupied[max(0,j-17):j+18] = True
        for j in sorted(keep):
            self.times.append(j/50+WINDOW/(2*RATE))
            self.power.append(float(min(1.,accents[j]/1.25)))

        # An optional swing needs 320 ms of windup and 330 ms to recover.
        # Leave space for the next shared hit instead of cutting a swing short.
        heavy = gaussian_filter1d((levels[4]>=3).astype(float),9)
        swings = {t:1. for t in self.landings}
        # A crash supplies its own neck motion, so finish the preceding
        # optional nod before the stick starts rising. Keep all kit hits.
        crash = [t for t,(name,_) in zip(hands[0].times,hands[0].events)
                 if name=='crash' and hands[0].crash_nod(t)[1]>.5]
        last = -1.
        for t,power in zip(self.times,self.power):
            j = round((t-WINDOW/(2*RATE))*50)
            depth = heavy[j]*smooth((self.drive[j]-1.12)/.82)*(.55+.45*power)
            if depth<.15 or any(abs(t-hit)<.65 for hit in self.landings):
                continue
            k = bisect_right(crash,t-.66)
            if k<len(crash) and crash[k]<t+.73:
                continue
            if t-last>=.65:
                swings[t] = depth
                last = t
        self.bangs = sorted(swings)
        self.depth = [swings[t] for t in self.bangs]

    def landing_at(self,t):
        i = bisect_right(self.landings,t+.95)-1
        if i>=0 and t-self.landings[i]<1.46:
            return self.landings[i]
        return None

    def together(self,t):
        """Blend the band into its existing windup, then let each player recover."""
        hit = self.landing_at(t)
        if hit is None:
            return 0.
        dt = t-hit
        return smooth((dt+.95)/.43)*(1.-smooth((dt-.34)/1.12))

    def ensemble(self,t):
        """One shared clock for the guitarist and drummer, including seeks."""
        i = bisect_right(self.landings,t+.52)-1
        if i<0:
            return 0.,0.
        dt = t-self.landings[i]
        if self.landings[i] in self.drops:
            return pulse(dt+.18,.26,.18),pulse(dt,.18,.30)
        return pulse(dt+.19,.33,.19),pulse(dt,.18,.27)

    def bang(self,t):
        """Signed neck pitch in degrees. Keep the impacts anchored to drum time."""
        pitch = 0.
        for i in range(bisect_right(self.bangs,t-.34),bisect_right(self.bangs,t+.32)):
            dt = t-self.bangs[i]
            pitch += self.depth[i]*(36.*pulse(dt-.045,.17,.285)
                                    -19.*pulse(dt+.145,.175,.16))
        return pitch

    def intensity(self,t,activity,heavy):
        if self.drive is None:
            return activity*(1.+2.*heavy)
        f = min(len(self.drive)-1,max(0.,(t-WINDOW/(2*RATE))*50))
        j = int(f)
        return float(self.drive[j]+(f-j)*(self.drive[min(j+1,len(self.drive)-1)]-self.drive[j]))

    def impulse(self,t):
        """Preparation, impact and damped recovery, independent of render FPS."""
        hit = prep = ring = 0.
        for i in range(bisect_right(self.times,t-.64),bisect_right(self.times,t+.32)):
            dt = t-self.times[i]
            amp = self.power[i]
            if dt<0.:
                prep += amp*smooth(1.-abs(dt+.17)/.15)
            else:
                ring += amp*sin(23.*dt)*exp(-9.*dt)*smooth((.64-dt)/.16)
            hit += amp*smooth(1.-abs(dt)/(.16 if dt<0. else .22))
        return hit,prep,ring

    def body(self,t,phase,activity,heavy):
        level = self.intensity(t,activity,heavy)
        active = smooth(level)
        weight = smooth((level-1.)/1.35)
        extreme = smooth((level-2.)/.86)
        hip,_,_ = self.impulse(t+.055)
        chest,wind,_ = self.impulse(t+.014)
        head,back,ring = self.impulse(t-.046)
        breath = sin(tau*t*.246)+.28*sin(tau*t*.41)
        wave = cos(tau*(phase-.065))*active
        sway = sin(pi*phase)*active
        lower = 3.2+.65*breath+1.6*weight+(1.+3.*weight)*hip
        upper = (3.3+2.6*weight+(1.+3.6*weight+3.*extreme)*chest
                 +.65*wave-2.8*weight*wind)
        nod = (1.3*sin(2.07*t)+(3.+2.*weight)*wave
               +(1.8+6.*weight+8.*extreme)*head-10.*extreme*back+3.*weight*ring)
        # The chest leads the chin. Limit the torso so the wrists retain
        # their reach at contact, and put the rest of the swing in the neck.
        prepare,land = self.ensemble(t)
        swing = self.bang(t)
        lead = self.bang(t+.055)
        upper += max(5.5-lower-upper,min(24.-lower-upper,.105*lead-3.*prepare+2.*land))
        nod += swing*(1.-.40*extreme)-11.*prepare
        if nod>30.:
            nod = 30.+11.*tanh((nod-30.)/11.)
        return level,lower,upper,float(nod),sway,breath
