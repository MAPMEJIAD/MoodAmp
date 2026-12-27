"""Track a comfortable movement pulse from a song, independently of playback."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import sys
from zipfile import BadZipFile

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import correlate, find_peaks

from . import separation

RATE = 11000
HOP = 110  # 100 observations per second
WINDOW = 512


def features(audio):
    frames = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP]
    mag = abs(np.fft.rfft(frames * np.hanning(WINDOW).astype('f'), axis=1))
    # Compress before differencing so quieter drum attacks remain audible.
    spec = np.log1p(5 * mag)
    flux = np.maximum(0, np.diff(spec, axis=0, prepend=spec[:1]))
    bass = flux[:, 2:8].mean(1)
    attacks = flux[:, 8:180].mean(1)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    low = np.linalg.norm(mag[:, 2:6], axis=1)
    mids = mag[:, 10:125]
    grit = np.exp(np.mean(np.log(mids + .001), axis=1)) / (mids.mean(1) + .001)
    # Mid-band sustain and articulation are proxies measured in the mix.
    # Retain low-mid fundamentals separately from the upper distortion band.
    body = np.linalg.norm(mag[:, 6:44], axis=1)
    edge = np.linalg.norm(mag[:, 44:150], axis=1)
    chord = np.sqrt(body * edge)
    pick = flux[:, 9:108].mean(1)
    # Multiple stable partials outside the bass range. Penalize flat drum
    # spectra and a single harmonic series (e.g. isolated voice).
    band = mag[:, 7:132]
    center = band[:,1:-1]
    peaks = ((center > band[:,:-2]) & (center >= band[:,2:]) &
             (center > band.max(1,keepdims=True)*.075))
    bins = np.arange(8,131)
    roots = np.arange(4.,23.,.0625)
    harmonic = (abs(bins - np.round(bins/roots[:,None])*roots[:,None]) < .85)
    count = peaks.sum(1)
    extra = count - (peaks.astype('f') @ harmonic.astype('f').T).max(1)
    upper = peaks[:,32:].astype('f')
    residual = upper.sum(1)-(upper @ harmonic[:,32:].astype('f').T).max(1)
    tonal = (np.clip((count-2)/4,0,1)*np.clip(extra/2,0,1)
             *np.clip(residual,0,1))
    return np.stack((bass, attacks, rms, low, grit, chord, pick, body, edge, tonal)).astype('f')


def guitar_activity(data, isolated=False):
    """100 Hz presence, signed picking motion and time since last attack."""
    bass, _, rms, low, grit, chord, pick, body, edge, tonal = data
    if isolated:
        evidence = np.clip(rms/max(.0005,np.percentile(rms,90)*.045),0,1)
    else:
        level = np.clip(chord/max(.045,np.percentile(chord,85)*.12),0,1)
        color = np.clip(edge/(body+.001)*9,0,1)*np.clip(body/(low+.01)*2,0,1)
        evidence = level*color*tonal*np.clip((.88-grit)*4,0,1)
    confidence = gaussian_filter1d(evidence, 6, mode='constant')
    present = np.zeros(len(rms), dtype='f')
    last = -100
    for i,c in enumerate(confidence):
        if c > (.22 if i-last < 27 else .45):
            last = i
        present[i] = i-last < 27
    attack = gaussian_filter1d(pick,1.3)
    onsets, _ = find_peaks(attack, distance=12,
        prominence=.54*uniform_filter1d(attack,120)+.014)
    events = np.zeros(len(rms),bool)
    for i in onsets:
        # A hard mute spreads energy across FFT bins like a pick attack.
        before = rms[max(0,i-10):i+1].mean()
        after = rms[i+5:i+14]
        if not len(after) or after.mean() < .18*before:
            continue
        if (present[i:i+10].any() and confidence[i:i+12].max()>.28
                and (isolated or pick[i] > .16*bass[i])):
            events[i] = True
    for i in np.flatnonzero(np.diff(present,prepend=0)>0):
        if not events[max(0,i-10):i+14].any():
            events[i] = True
    clock = np.arange(len(rms))
    age = (clock-np.maximum.accumulate(np.where(events,clock,-100)))/100
    u = np.minimum(age/.19,1)
    stroke = gaussian_filter1d(np.sin(2*np.pi*u)*np.sin(np.pi*u),1.6)
    return np.vstack((present, stroke, age, confidence))


SECTIONS = ('Вступление', 'Нарастание', 'Куплет', 'Рифф', 'Инструментал')
REASONS = ('Медленный устойчивый рифф', 'Нет тяжёлой партии',
           'Слишком быстрый пульс', 'Частые атаки или короткие аккорды',
           'Слабая перегруженная середина', 'Нет устойчивой пульсации ударных',
           'Не хватает четырёх устойчивых тактов', 'Сетка ещё уточняется',
           'Темп меняется более чем на 9 BPM', 'Нет отчётливых атак в середине')


def deep_plan(beats, offset, data, modes, hits, heavy, complete):
    """Non-overlapping phrases. Only commit when all 16 beats are known."""
    _, _, _, _, grit, chord, pick, body, edge = data[:9]
    result = np.zeros((9, len(modes)), dtype='f')
    kick, score, attacks, sustain, distortion, drums, stable, reason, start = result
    start.fill(-1)
    reason.fill(6 if complete else 7)
    score[:] = heavy
    kick[hits] = 1
    kick[:] = uniform_filter1d(kick, 11)*11
    mid = gaussian_filter1d(chord, 5)
    # Remove isolated clicks; require energy on both sides of 945 Hz.
    drive = np.clip(grit/.7, 0, 1)*np.clip(edge/(body+.01)*3, 0, 1)
    floor = max(.08, np.percentile(mid, 80)*.44)
    attack = gaussian_filter1d(pick, 1.6)
    onsets, _ = find_peaks(attack, distance=11,
        prominence=.55*uniform_filter1d(attack, 150)+.018)
    onsets = onsets[mid[onsets] > floor]
    down = beats[offset::4]
    bars = []
    for a,b in zip(down,down[1:]):
        seconds = (b-a)/100
        peaks = onsets[(onsets >= a) & (onsets < b)]
        cuts = np.unique(np.r_[a, peaks, b])
        lengths = [np.count_nonzero(mid[x:y] > floor)/100 for x,y in zip(cuts,cuts[1:])]
        hold = sum(t*t for t in lengths)/max(.01,sum(lengths))
        count = np.count_nonzero((hits >= a) & (hits < b))
        bpm = 240/seconds
        articulation = len(peaks)/seconds
        saturation = np.median(drive[a:b])
        attacks[a:b], sustain[a:b] = articulation, hold
        distortion[a:b], drums[a:b] = saturation, count
        why = 0
        if modes[a] < 3 or heavy[a] < .61:
            why = 1
        elif bpm > 102:
            why = 2
        elif articulation > 3.6 or hold < .36 or sum(lengths) < .57*seconds:
            why = 3
        elif saturation < .49:
            why = 4
        elif not 1 <= count <= 6:
            why = 5
        bars.append((why,bpm))
        if complete:
            reason[a:b] = why or 6
    if not complete:
        return result
    next_free = 0
    for k in range(len(bars)-3):
        phrase = bars[k:k+4]
        a,b = down[k:k+2]
        good = sum(why == 0 for why,_ in phrase)
        if k < next_free:
            continue
        stable[a:b] = good
        if phrase[0][0] or good < 3:
            continue
        rates = [rate for _,rate in phrase]
        if max(rates) > 102:
            reason[a:b] = 2
            continue
        if max(rates)-min(rates) > 9:
            reason[a:b] = 8
            continue
        if any(why in (1,2,3,4) for why,_ in phrase):
            continue
        end = down[k+4]
        # Reject sustained noise with no articulated or repeating guitar part.
        if attacks[a:end].mean() < .32:
            reason[a:b] = 9
            continue
        start[a:end] = 4*k
        reason[a:end] = 0
        stable[a:end] = good
        next_free = k+4
    return result


def arrangement(beats, offset, energy, density, grit, low, bass):
    # 100 Hz envelopes. Require a short sub-bass attack above its local bed.
    bed = uniform_filter1d(low, 55)
    strength = bass * np.clip(low / (bed + .4) - 1, 0, 3)
    hits, _ = find_peaks(strength, height=1.1, distance=37, prominence=.85)
    nod = np.zeros_like(energy)
    for hit in hits:
        start, end = max(0, hit-19), min(len(nod), hit+27)
        t = np.arange(start, end)-hit
        nod[start:end] = np.maximum(nod[start:end],
            .5 + .5*np.cos(np.pi*t/np.where(t < 0, 19, 27)))
    fallback = .5 + .5*np.cos(2*np.pi*np.arange(len(nod))/100)
    trust = gaussian_filter1d(np.minimum(1, uniform_filter1d(nod, 175)*9), 18)
    nod = nod*trust + fallback*(1-trust)

    # Summarise complete bars. Compare the pattern of sixteen subdivisions
    # against earlier bars to distinguish a repeating riff from fills.
    edges = np.unique(np.r_[0, beats[offset::4], len(energy)])
    bed_level = np.median(low)
    typical_grit = np.median(grit)
    typical_drive = np.median(density)
    typical_energy = np.median(energy)
    modes = np.zeros_like(energy)
    scores = np.zeros_like(energy)
    patterns = []
    current, age, previous = 0, 0, 0.
    for bar, (a,b) in enumerate(zip(edges, edges[1:])):
        level = energy[a:b].mean()
        # Two-bar context damps out individual drum fills and vocal pauses.
        start = edges[max(0,bar-1)]
        texture = grit[start:b].mean()
        drive = density[start:b].mean()
        sustained = energy[start:b].mean()
        indices = np.linspace(a,b-1,16).astype(int)
        pattern = gaussian_filter1d(bass[a:b], 4)[indices-a]
        pattern -= pattern.mean()
        pattern /= np.linalg.norm(pattern) + .001
        repeat = max([pattern @ p for p in patterns[-8:]] or [0])
        patterns.append(pattern)
        heavy = .48*level + .22*min(1,texture*2.7) + .18*min(1,drive*1.6) + .12*max(0,repeat)
        scores[a:b] = heavy
        if current == 0 and sustained < .16 and low[a:b].mean() < bed_level:
            candidate = 0  # intro
        elif current in (0,1) and sustained < .64 and bar < 20:
            candidate = 1
        elif sustained < typical_energy*(.82 if current >= 3 else .88) or (
                texture < typical_grit*(.97 if current == 2 else .925)
                and low[start:b].mean() > 1.18*bed_level and drive < typical_drive*1.08):
            candidate = 2
        elif level > previous + .13 and heavy < .74:
            candidate = 1  # build
        elif heavy > (.61 if current in (3,4) else .72):
            candidate = 4 if drive > 1.11*typical_drive and repeat < .8 else 3
        else:
            candidate = 2  # verse / restrained playing
        if (age >= 2 and candidate != current) or bar == 0:
            current, age = candidate, 0
        modes[a:b] = current
        age += 1
        previous = level
    return nod, modes, hits, scores


def _riff_change(grid, beat):
    """Compare two bars on each side, rejecting changes as small as a fill."""
    beats, offset, levels = grid
    i = offset + beat
    if len(levels) < 25 or i < 8 or i+8 >= len(beats):
        return 0.
    patterns, energy, sustain = [], [], []
    for j in range(i-8,i+8,4):
        a,b = round(beats[j]*50),round(beats[j+4]*50)
        # A kick just before a downbeat belongs to the new bar. Quantise
        # against the local beat lengths rather than assuming a fixed BPM.
        lo,hi = max(0,a-4),b-4
        parts = []
        for row,threshold in ((18,1.1),(24,.5)):
            times = (lo+np.flatnonzero(levels[row,lo:hi]>=threshold))/50 + WINDOW/(2*RATE)
            slots = np.rint(np.interp(times,beats[j:j+5],np.arange(5))*4).astype(int)%16
            parts.append(np.bincount(slots,minlength=16)>0)
        patterns.append(np.concatenate(parts))
        energy.append(levels[0,a:b].mean())
        sustain.append(levels[8,(a+b)//2])
    p = np.asarray(patterns,float)
    before,after = p[:2].mean(0),p[2:].mean(0)
    change = abs(before-after).sum()
    variation = .5*(abs(p[0]-p[1]).sum()+abs(p[2]-p[3]).sum())
    fewer = before.sum()-after.sum()
    longer = np.mean(sustain[2:])-np.mean(sustain[:2])
    drop = np.mean(energy[:2])-np.mean(energy[2:])
    # Require a sustained rhythmic change AND a landing after a build.
    # A loud hit, a quieter verse or a regular heavy riff alone won't do.
    if change < 8 or change < variation+1 or fewer < 3 or (longer < .2 and drop < .13):
        return 0.
    return change-variation + .5*fewer


def deep_windows(grid):
    """Locate the actual riff entrance within each stretch eligible for Deep."""
    beats, offset, levels = grid
    windows = []
    for start in np.unique(levels[13]):
        if start < 0:
            continue
        if windows and windows[-1][1] == start:
            windows[-1][1] += 16
        else:
            windows.append([int(start),int(start)+16])

    builds = []
    for index,window in enumerate(windows):
        start,stop = window
        # Prefer the original entrance on a tie. Search at most three bars
        # ahead, with two confirmed heavy bars following the new entrance.
        choices = range(start,min(start+12,stop-8)+1,4)
        entrance = max(choices,key=lambda b:_riff_change(grid,b))
        if entrance == start:
            continue
        # A shifted four-bar phrase may need the qualifying bars immediately
        # after it. Code 6 means the bar alone passed all local Deep tests.
        limit = windows[index+1][0] if index+1<len(windows) else len(beats)-offset-1
        while stop-entrance < 16 and stop+4 <= limit:
            j = offset+stop
            mid = round(beats[j+2]*50)
            if levels[12,mid] != 6 or levels[22,mid] > .5:
                break
            stop += 4
        if stop-entrance >= 12:
            builds.append((start,entrance))
            window[:] = entrance,stop
    return windows, builds


def held_riffs(grid, deep):
    """Plan a single fast entrance for a repeated heavy phrase, in beats."""
    beats,offset,levels = grid
    if len(levels)<25:
        return []
    bars = (len(beats)-offset-1)//4
    if bars < 4:
        return []
    signatures = np.zeros((bars,48))
    strong = np.zeros(bars,bool)
    playable = np.zeros(bars,bool)
    breakdown = np.zeros(bars,bool)
    bpm = np.zeros(bars)
    for k in range(bars):
        i = offset+4*k
        a,b = round(beats[i]*50),round(beats[i+4]*50)
        part = levels[:,a:b]
        bpm[k] = 240/(beats[i+4]-beats[i])
        if not part.shape[1] or part[20].max()>.5:
            continue
        mid = part[:,part.shape[1]//2]
        guitar = part[14].mean()
        playable[k] = (mid[4]>=2 and mid[6]>=.56 and mid[9]>=.48 and guitar>=.42)
        if not playable[k]:
            continue
        breakdown[k] = part[22].mean()>.5
        strong[k] = (mid[4]>=3 and mid[6]>=.68 and mid[9]>=.60 and guitar>=.68 and
                     .25<=mid[7]<=3.65 and mid[10]>=1)
        # Compare kick, broad transient and pick patterns independently.
        # Binary sixteenths are insensitive to the volume of a repeated hit.
        lo,hi = max(0,a-4),b-4
        events = (levels[18,lo:hi]>=1.1,levels[24,lo:hi]>0,
                  np.diff(levels[16,lo:hi],prepend=0)<0)
        for channel,mask in enumerate(events):
            times = (lo+np.flatnonzero(mask))/50+WINDOW/(2*RATE)
            slots = np.rint(np.interp(times,beats[i:i+5],np.arange(5))*4).astype(int)%16
            signatures[k,16*channel+slots] = 1.
    signatures /= np.maximum(1.,np.linalg.norm(signatures,axis=1,keepdims=True))

    # Look up to four bars both ways. Require a repeating pattern or a
    # run of muted accents. A single missing label cannot split a phrase.
    confirmed = np.zeros(bars,bool)
    for k in np.flatnonzero(strong):
        lo,hi = max(0,k-4),min(bars,k+5)
        similar = signatures[lo:hi]@signatures[k]
        peers = strong[lo:hi] & (abs(bpm[lo:hi]-bpm[k])<=8)
        confirmed[k] = (np.count_nonzero(peers & (similar>=.55))>=3 or breakdown[k])
    linked = confirmed.copy()
    anchors = np.flatnonzero(confirmed)
    for left,right in zip(anchors,anchors[1:]):
        if right-left<=3 and playable[left:right+1].all() and np.ptp(bpm[left:right+1])<=8:
            linked[left:right+1] = True
    result = []
    # A sustained tempo change separates two phrases even without a pause.
    boundaries = np.flatnonzero((linked[1:]!=linked[:-1]) | (abs(np.diff(bpm))>10))+1
    edges = np.r_[0,boundaries,bars]
    for first,last in zip(edges,edges[1:]):
        if not linked[first]:
            continue
        if last-first<4 or confirmed[first:last].sum()<3:
            continue
        start,stop = int(4*first),int(4*last)
        # A planned full fold owns its preparation, ascent and recovery.
        if any(start<end+18 and stop+18>begin for begin,end in deep):
            continue
        result.append((start,stop))
    return result


def smoothstep(x):
    u = np.clip(x, 0, 1)
    return u*u*(3-2*u)


def musical_stops(rms):
    """100 Hz. Only react to gaps flanked by music, never the intro or fade."""
    level = gaussian_filter1d(rms, 1.4)
    threshold = max(.0004, .045*np.percentile(level, 85))
    edges = np.flatnonzero(np.diff((level < threshold).astype(int), prepend=0, append=0))
    rest, restart = np.zeros((2, len(level)), dtype='f')
    for a,b in edges.reshape(-1,2):
        if b-a < 30 or a < 12 or b+12 > len(level):
            continue
        before = level[max(0,a-55):a]
        after = level[b:b+55]
        if min(np.percentile(before, 75), np.percentile(after, 75)) < 3*threshold:
            continue
        t = np.arange(b-a)
        rest[a:b] = smoothstep(t/12)*smoothstep((b-a-t)/9)
        end = min(len(level), b+26)
        restart[b:end] = np.sin(np.pi*np.arange(end-b)/26)**2
    return rest, restart


def breakdowns(downbeats, chord, guitar, details, kick_frames):
    """Repeated muted chords with coincident drum accents, separated by space."""
    weight, impact = np.zeros((2, len(chord)), dtype='f')
    if len(downbeats) < 3:
        return weight, impact
    mid = gaussian_filter1d(chord, 2)
    reference = max(.08, np.percentile(mid, 80))
    # Attack age resets on a pick, including re-entry after a muted chord.
    picks = np.flatnonzero(guitar[2] == 0)
    hits = []
    for k in kick_frames:
        j = np.searchsorted(picks,k-8)
        if j == len(picks) or picks[j] > k+10:
            continue
        if mid[k:k+15].max() >= .57*reference and (not hits or k-hits[-1] >= 24):
            hits.append(int(k))
    hits = np.asarray(hits, dtype=int)
    matched = []
    for a,b in zip(downbeats, downbeats[1:]):
        # Accept a slightly early downbeat in the bar that it anticipates.
        times = hits[(hits >= a-6) & (hits < b-6)]
        bar = mid[a:b]
        gaps = bar < .38*np.percentile(bar, 85)
        sparse = (gaps.mean() >= .125 and uniform_filter1d(gaps.astype(float), 14).max() > .85)
        matched.append(2 <= len(times) <= 5 and sparse and
                       details[1,a] >= .53 and details[4,a] >= .46 and
                       details[2,a] <= 4.2 and details[8,a] < 0 and
                       guitar[0,a:b].mean() >= .23)
    # A single drum fill is not enough. Merge consecutive qualifying bars.
    edges = np.flatnonzero(np.diff(np.asarray(matched,int), prepend=0, append=0))
    for first,last in edges.reshape(-1,2):
        if last-first < 2:
            continue
        a,b = downbeats[first], downbeats[last]
        lo,hi = max(0,a-28), min(len(mid),b+24)
        t = np.arange(lo,hi)
        weight[lo:hi] = smoothstep((t-a+28)/22)*smoothstep((b+24-t)/24)
        for k in hits[(hits >= a-6) & (hits < b-6)]:
            # Wind up before the transient. Keep a low stance between hits.
            l,r = max(0,k-15),min(len(mid),k+37)
            d = np.arange(l,r)-k
            shape = smoothstep(1-d/np.where(d<0,-15,37))
            impact[l:r] = np.maximum(impact[l:r],shape)
    return weight, impact


def beat_map(data, complete=True, stem=None, drums=None):
    bass, attacks, rms, low, grit = data[:5]
    # Keep silence, loudness and arrangement density tied to the audible mix.
    # Gently fall back to mix timing during passages without a drum part.
    timing = attacks
    if drums is not None:
        level = gaussian_filter1d(drums[2], 12)
        reference = gaussian_filter1d(rms, 12)
        trust = np.clip((level - .001) / (.15 * reference + .001), 0, 1)
        bass = bass + trust * (drums[0] - bass)
        low = low + trust * (drums[3] - low)
        timing = attacks + trust * (drums[1] - attacks)

    def novelty(x):
        x = np.maximum(0, x - uniform_filter1d(x, 25))
        return np.minimum(4, x / (.015 + uniform_filter1d(x, 400)))

    bass = novelty(bass)
    pulse = gaussian_filter1d(.55 * bass + .45 * novelty(timing), 1.15)
    n = len(pulse)
    # Choose the dance pulse (roughly 68–150 BPM), folding fast subdivisions.
    lags = np.arange(40, 89)
    centers = np.arange(0, n, 200)
    scores = []
    transitions = 6 * np.abs(np.log(lags[:, None] / lags))
    links = []
    for center in centers:
        part = pulse[max(0, center-500):center+500]
        part = part - part.mean()
        ac = correlate(part, part, mode="full", method="fft")[len(part)-1:]
        ac = np.pad(ac / max(float(ac[0]), 1e-6), (0, 360))
        value = ac[lags] + .55 * ac[2*lags] + .25 * ac[3*lags]
        value -= .23 * np.log(lags / 55)**2
        if scores:
            previous = scores[-1][:, None] - transitions
            links.append(previous.argmax(0))
            value += previous.max(0)
        scores.append(value)
    k = scores[-1].argmax()
    path = [lags[k]]
    for link in reversed(links):
        k = link[k]
        path.append(lags[k])
    periods = np.interp(np.arange(n), centers, path[::-1])
    # Dynamic programming across onsets. Missing kicks can be crossed in time.
    score = np.zeros(n + 90)
    prev = np.zeros(n, dtype=int)
    distances = np.arange(28, 91)
    penalties = 32 * np.log(distances[None, :] / lags[:, None])**2
    for i, lag in enumerate(np.rint(periods).astype(int)):
        options = score[i:i+63][::-1] - penalties[lag-40]
        j = options.argmax()
        prev[i] = i - distances[j]
        score[i+90] = pulse[i] + .08 + options[j]
    end = int(round(periods[-1]))
    i = n - end + score[-end:].argmax()
    beats = []
    while i >= 0:
        beats.append(i)
        i = prev[i]
    beats = np.array(beats[::-1])
    # Estimate the strongest of four phases, without letting one loud hit decide.
    accents = (pulse + .55 * gaussian_filter1d(bass, 2))[beats]
    offset = np.argmax([accents[j::4].sum() for j in range(4)])
    energy = gaussian_filter1d(rms, 24)
    floor, peak = np.percentile(energy, [15, 90])
    intensity = np.clip((energy - .75*floor) / max(peak - .75*floor, .005), 0, 1)
    active = np.clip((gaussian_filter1d(rms, 7) - .0003) / .004, 0, 1)
    density = uniform_filter1d(novelty(attacks), 120)
    nod, modes, hits, scores = arrangement(beats, offset, intensity, density, grit, low, bass)
    source = data if stem is None else stem
    guitar = guitar_activity(source, stem is not None)
    details = deep_plan(beats, offset, source, modes, hits, scores, complete)
    strength = bass * np.clip(low/(uniform_filter1d(low,55)+.4)-1,0,3)
    candidates,_ = find_peaks(strength,height=.45,distance=14,prominence=.35)
    kicks = np.zeros(n)
    kicks[candidates//2*2] = strength[candidates]
    # Broadband transients support timing between kicks, without assigning
    # individual drum labels.
    snap = gaussian_filter1d(novelty(timing), 1.)
    transients,_ = find_peaks(snap, height=2.1, distance=18, prominence=1.5)
    drum = np.zeros(n)
    drum[transients//2*2] = snap[transients]
    rest, restart = musical_stops(rms)
    breakdown, impact = breakdowns(beats[offset::4], source[5], guitar, details,
                                    candidates[strength[candidates] >= 1.1])
    return (beats / 100 + WINDOW / (2 * RATE), int(offset),
            np.vstack((intensity, active, density, nod, modes, details, guitar,
                       kicks, np.full(n,stem is not None), rest, restart,
                       breakdown, impact, drum))[:, ::2].astype('f'))


def _decode_features(ffmpeg, path, cancel, preview=None):
    cmd = [ffmpeg, '-nostdin', '-v', 'error', '-i', str(path), '-vn',
           '-ac', '1', '-ar', str(RATE), '-f', 'f32le', 'pipe:1']
    chunks = []
    tail = np.empty(0, dtype='f')
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            while not cancel.is_set():
                raw = proc.stdout.read(4 * RATE * 6)
                if not raw:
                    break
                audio = np.concatenate((tail, np.frombuffer(raw, '<f4')))
                if len(audio) < WINDOW:
                    break
                chunk = features(audio)
                chunks.append(chunk)
                tail = audio[chunk.shape[1]*HOP:]
                if len(chunks) == 2 and preview and not cancel.is_set():
                    preview(beat_map(np.concatenate(chunks, axis=1), complete=False))
        finally:
            if cancel.is_set() and proc.poll() is None:
                proc.terminate()
    if not cancel.is_set() and not proc.returncode and chunks:
        return np.concatenate(chunks, axis=1)


def _track_features(track, frames, cancel):
    """Match the mix's 100 Hz FFT grid, including the last partial chunk."""
    result = np.empty((10, frames), dtype='f')
    for start in range(0, frames, 600):
        if cancel.is_set():
            return None
        end = min(frames, start+600)
        result[:, start:end] = features(track[start*HOP:(end-1)*HOP+WINDOW])
    return result


def _separated_map(mix, tracks, cancel, sidecar=None):
    frames = mix.shape[1]
    samples = (frames-1)*HOP + WINDOW
    if len(tracks) < samples:
        tracks = np.pad(tracks, ((0, samples-len(tracks)), (0, 0)))
    guitar = sidecar if sidecar is not None else _track_features(tracks[:, 0], frames, cancel)
    drums = _track_features(tracks[:, 1], frames, cancel)
    if cancel.is_set():
        return None
    beats, offset, levels = beat_map(mix, stem=guitar, drums=drums)
    # Diagnostic rows 25..30, RMS of the six mono analysis channels at 50 Hz.
    meters = []
    for track in tracks[:samples].T:
        if cancel.is_set():
            return None
        windows = np.lib.stride_tricks.sliding_window_view(track, WINDOW)[::2*HOP]
        meters.append(np.sqrt(np.einsum('ij,ij->i', windows, windows) / WINDOW))
    return beats, offset, np.vstack((levels, *meters))


def _read_grid(path, rows):
    try:
        with np.load(path, allow_pickle=False) as saved:
            beats, offset, levels = saved['beats'], int(saved['offset']), saved['levels']
        if (levels.ndim == 2 and levels.shape[0] == rows and levels.shape[1] >= 100
                and beats.ndim == 1 and len(beats) >= 2 and np.all(np.diff(beats) > 0)
                and 0 <= offset < 4 and np.isfinite(levels).all()):
            return beats, offset, levels
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        pass


def _save_grid(path, result):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / 'grid.npz'
            np.savez_compressed(part, beats=result[0], offset=result[1], levels=result[2])
            os.replace(part, path)
    except OSError as exc:
        print(f'Rhythm cache: {exc}', file=sys.stderr)


def analyze(ffmpeg, path, cancel, publish, *, demucs=False, report=lambda message: None):
    """Publish a playable Classic grid first, then optionally refine it offline."""
    src = Path(path)
    stat = src.stat()
    sidecar = src.with_suffix('.guitar.wav')
    isolated = sidecar.is_file()
    stamp = sidecar.stat().st_mtime_ns if isolated else 0
    key = hashlib.sha256(f'v11:{src.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{stamp}'.encode()).hexdigest()
    folder = separation.CACHE / 'beats'
    cache = folder / (key + '.npz')
    enhanced = folder / f'{key}-{separation.MODEL}-v1.npz'
    if cancel.is_set():
        return
    if demucs:
        ready = _read_grid(enhanced, 25 + len(separation.SOURCES))
        if ready is not None:
            if not cancel.is_set():
                publish(ready)
                report('Demucs · кэш' + (' · гитара из WAV' if isolated else ''))
            return

    classic = _read_grid(cache, 25)
    if classic is not None and not cancel.is_set():
        publish(classic)
    run_model = demucs and separation.available()
    data = stem = None
    if classic is None or run_model:
        preview = publish if classic is None and not isolated else None
        data = _decode_features(ffmpeg, src, cancel, preview)
        if data is None or data.shape[1] < 200 or cancel.is_set():
            if not cancel.is_set():
                report('Слишком короткий трек или ошибка декодирования')
            return
        if isolated:
            values = _decode_features(ffmpeg, sidecar, cancel)
            if cancel.is_set():
                return
            if values is not None:
                stem = np.zeros_like(data)
                length = min(values.shape[1], data.shape[1])
                stem[:, :length] = values[:, :length]
        if classic is None:
            classic = beat_map(data, stem=stem)
            if cancel.is_set():
                return
            publish(classic)
            _save_grid(cache, classic)

    if cancel.is_set():
        return
    if not run_model:
        report('Classic · Demucs не установлен' if demucs else 'Classic')
        return
    samples = (data.shape[1]-1)*HOP + WINDOW
    try:
        separated = separation.separate(ffmpeg, src, RATE, samples, cancel, report)
        if separated is None or cancel.is_set():
            return
        tracks, device = separated
        report(f'{device} · уточнение ритма')
        result = _separated_map(data, tracks, cancel, stem)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        if not cancel.is_set():
            print(f'Demucs: {exc}', file=sys.stderr)
            report(f'Classic · ошибка Demucs · {str(exc)[:65]}')
        return
    if result is not None and not cancel.is_set():
        publish(result)
        _save_grid(enhanced, result)
        report(f'{device} · готово' + (' · гитара из WAV' if stem is not None else ''))
