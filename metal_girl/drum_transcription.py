"""Transcribe full-band Demucs drums locally. Models are installed explicitly."""
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from . import separation

# ADTOF Frame_RNN (CC BY-NC-SA 4.0) and Magenta Onsets and Frames (Apache 2.0).
# See README for authors, conversion and licenses. Never fetch at playback.
MODELS = (
    ('adtof-drums-onnx', 'd0e809bb1c1b6fe8a4a00c576852117a0636ab5a',
     'adtof_frame_rnn.onnx', '189ca3c2bc7339a5f0fdc0bb11069d4bcc4fafabd142e945228c368c379b6227'),
    ('oaf-drums-onnx', '771fd5529062b9f6f0b58f01cc4b9819db046f4a',
     'oaf_drums.onnx', '23d4b05ce7e9715bdb4396823d68bc886e8a958fa9f6266c0f7132b78098b521'),
)
SR = 44100
STEP = 441
BLOCK = 1200  # 12 s of predictions with recurrent context on either side
CONTEXT = 150


def available():
    return (all((separation.CACHE/'models'/m[2]).is_file() for m in MODELS)
            and find_spec('onnxruntime') is not None)


def download_weights():
    folder = separation.CACHE/'models'
    folder.mkdir(parents=True, exist_ok=True)
    for repo, revision, name, digest in MODELS:
        path = folder/name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        url = f'https://huggingface.co/thebluescreen/{repo}/resolve/{revision}/{name}'
        with urlopen(url, timeout=120) as response:
            data = response.read(6_000_000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'{name} checksum mismatch')
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            part = Path(tmp)/name
            part.write_bytes(data)
            os.replace(part, path)


def sessions():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    models = []
    for _, _, name, digest in MODELS:
        data = (separation.CACHE/'models'/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'{name} checksum mismatch')
        models.append(ort.InferenceSession(data, options, providers=['CPUExecutionProvider']))
    return models


def predict(models, audio, cancel, report):
    """Stitch unpadded centres on a global 10 ms grid, then pick peaks once."""
    frames = (len(audio)+STEP-1)//STEP
    activations = np.empty((frames, 5), dtype='f')
    probs = np.empty((frames, 8), dtype='f')
    velocity = np.empty_like(probs)
    energy = np.empty((frames, 2), dtype='f')
    adtof, oaf = models
    for start in range(0, frames, BLOCK):
        if cancel.is_set():
            return None
        end = min(start+BLOCK, frames)
        left = max(0, start-CONTEXT)
        x = audio[left*STEP:(end+CONTEXT)*STEP]
        if len(x)<2049 or not np.isfinite(x).all():
            raise ValueError('Invalid drum audio')
        batch = {'waveform': np.clip(x, -1, 1)[None]}
        a, = adtof.run(['activations'], batch)
        if cancel.is_set():
            return None
        p, v = oaf.run(['onset_probs', 'velocity'], batch)
        for dest, values, n in ((activations, a, (len(x)+STEP-1)//STEP),
                                (probs, p, len(x)//STEP+1), (velocity, v, len(x)//STEP+1)):
            if values.shape != (1, n, dest.shape[1]) or not np.isfinite(values).all():
                raise ValueError('Invalid kit prediction')
            dest[start:end] = values[0, start-left:end-left]
        block = audio[start*STEP:end*STEP]
        samples = np.pad(block, (0, (end-start)*STEP-len(block))).reshape(-1, STEP)
        energy[start:end, 0] = samples.std(axis=1)
        # Second difference emphasizes high-frequency cymbal decay.
        energy[start:end, 1] = np.diff(samples, n=2, axis=1).std(axis=1)
        report(f'ADTOF + OaF · распознавание ударных · {100*end//frames}%')
    return activations, probs, velocity, energy


def rolls(drums):
    """Mark actual snare/tom onsets only. Never invent missing strokes."""
    mask = np.zeros_like(drums)
    hits = find_peaks(np.pad(drums, 1), height=.01, distance=6)[0]-1
    for group in np.split(hits, np.flatnonzero(np.diff(hits)>22)+1):
        if len(group)<5:
            continue
        gaps = np.diff(group)
        # Require a regular core. Permit changes of subdivision within a run.
        step = np.median(gaps)
        if (np.abs(gaps-step) <= max(2, .22*step)).sum() >= .6*len(gaps):
            mask[group] = drums[group]
    return mask


def open_hat(high, t, next_hit):
    # A subsequent attack or a ringing crash can mimic a long release.
    end = min(len(high), next_hit-1, t+17)
    if end<t+10:
        return False
    floor = np.median(high[max(0,t-6):t+1])
    attack = high[max(0,t-1):t+5].max()
    tail = np.median(high[t+7:end])
    return tail > floor+.32*max(.0003, attack-floor)


def classify(activations, probs, velocity, energy):
    """ADTOF owns timing. OaF refines strength and the combined cymbal class."""
    n = len(activations)
    kit = np.zeros((7, n), dtype='f')  # kick, snare, tom, closed, open, ride, crash
    level, high = energy.T
    audible = maximum_filter1d(level, 7) > max(.0006, .015*np.percentile(level, 95))
    percussive = np.maximum(0., level-uniform_filter1d(level, 11))
    scale = max(.001, np.percentile(percussive, 98))
    # Local average from -100 to +10 ms. Use independent peaks for unisons.
    baseline = uniform_filter1d(activations, 12, axis=0, origin=4, mode='constant')
    events = []
    for i, (threshold, gap) in enumerate(zip((.22,.24,.32,.22,.30), (5,6,6,6,7))):
        signal = activations[:, i]
        peaks = find_peaks(np.pad(signal, 1), distance=gap)[0]-1
        keep = audible[peaks] & (signal[peaks] >= threshold+baseline[peaks,i])
        events.append(peaks[keep])
    other = np.zeros(n, bool)
    for peaks in events:
        other[peaks] = True
    attacks = np.flatnonzero(other)
    for i, peaks in enumerate(events):
        for t in peaks:
            start, end = max(0,t-2), min(n,t+3)
            region = probs[start:end]
            lane = channel = i
            if i==3:
                idx = np.searchsorted(attacks, t+3)
                upcoming = attacks[idx] if idx<len(attacks) else n
                if open_hat(high, t, upcoming):
                    lane = 4
            elif i==4:
                # The kit has no cowbell. Route bell articulation to ride.
                channel = 4+region[:,4:7].max(axis=0).argmax()
                lane = 6 if channel==6 and region[:,6].max()>=.12 else 5
            k = start+region[:,channel].argmax()
            trust = np.clip((probs[k,channel]-.12)/.5, 0, 1)
            transient = min(1., percussive[start:end+2].max()/scale)
            estimate = .23+.49*transient+.28*activations[t,i]
            kit[lane,t] = np.clip(estimate+trust*(velocity[k,channel]-estimate), .15, 1.)
    return kit


def to_grid(kit, columns, delay):
    """Convert 100 Hz absolute audio times to centred 50 Hz player columns."""
    kick, snare, tom = kit[:3]
    lanes = (kick, snare, kit[3:].max(axis=0), tom, rolls(np.maximum(snare, tom)), *kit[3:])
    grid = np.zeros((len(lanes), columns), dtype='f')
    for row, lane in zip(grid, lanes):
        hits = np.flatnonzero(lane)
        cols = np.rint((hits-100*delay)/2).astype(int).clip(0,columns-1)
        np.maximum.at(row, cols, lane[hits])
    return grid


def transcribe(path, columns, delay, cancel, report):
    report('ADTOF + OaF · загрузка моделей')
    if abs(path.stat().st_size/4/SR - columns/50)>.15:
        raise ValueError('Drum stem duration mismatch')
    # Release the mapping before Windows removes the temporary directory.
    audio = np.memmap(path, mode='r', dtype='<f4')
    try:
        predictions = predict(sessions(), audio, cancel, report)
    finally:
        del audio
    if predictions is None or cancel.is_set():
        return None
    return to_grid(classify(*predictions), columns, delay)
