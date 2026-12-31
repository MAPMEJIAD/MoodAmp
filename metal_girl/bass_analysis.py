"""Bass attack and pitch estimates on a 10 ms clock, separate from the drum lanes."""
from pathlib import Path
import hashlib
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks, resample_poly

from .separation import CACHE


def extract(audio, isolated=False, cancel=None):
    """2 kHz mono. Columns: time, pitch (MIDI), force, duration."""
    pad = np.pad(audio,120)
    window = np.hanning(240).astype('f')
    frames = np.lib.stride_tricks.sliding_window_view(pad,240)[::20]
    blocks = []
    for i in range(0,len(frames),1500):
        if cancel is not None and cancel.is_set():
            return np.empty((0,4))
        blocks.append(abs(np.fft.rfft(frames[i:i+1500]*window,512))[:,7:69])
    mag = np.concatenate(blocks)
    low = mag[:,:32]
    energy = np.linalg.norm(low,axis=1)
    ref = max(.01,np.percentile(energy,90))
    bins = low.argmax(axis=1)
    power = low.max(axis=1)/ref
    pitch = median_filter(bins,size=5)
    # Reject decaying kick sweeps and broadband transients without a stable tail.
    flux = np.linalg.norm(np.maximum(0,np.diff(mag,axis=0,prepend=0)),axis=1)/ref
    peaks,_ = find_peaks(gaussian_filter1d(flux,1),distance=8,
                         prominence=.013 if isolated else .028)
    events = []
    for j in peaks:
        tail = slice(j+4,j+11)
        notes = pitch[tail]
        if len(notes)<5 or np.ptp(notes)>(4 if isolated else 2):
            continue
        k = int(np.median(notes))
        if np.median(power[tail]) < (.035 if isolated else .105):
            continue
        if not isolated and (k==0 or np.median(power[tail]) < .29*power[j:j+5].max()):
            continue
        freq = (7+k)*2000/512
        note = round(69+12*np.log2(freq/440))
        # The leading edge of the symmetric Hann window precedes the attack.
        t = (j+2)*.01
        if events:
            events[-1][3] = min(events[-1][3],t-events[-1][0])
        quiet = np.flatnonzero(power[j+6:j+106]<.055)
        duration = .06+.01*quiet[0] if quiet.size else 1.06
        events.append([t,note,min(1.,.24+2.6*flux[j]),duration])
    return np.asarray(events,dtype='f').reshape(-1,4)


def bass_events(path, ffmpeg, cancel, stem=None, rate=11000, prefer_stem=False):
    src = Path(path)
    stat = src.stat()
    key = hashlib.sha256(f'{src.resolve()}:{stat.st_size}:{stat.st_mtime_ns}'.encode()).hexdigest()
    folder = CACHE/'bass-v1'
    folder.mkdir(exist_ok=True,parents=True)
    file = folder/(key+('-stem.npy' if stem is not None else '-mix.npy'))
    if prefer_stem and (folder/(key+"-stem.npy")).exists():
        file = folder/(key+"-stem.npy")
    if file.exists():
        try:
            a = np.load(file,allow_pickle=False)
            if a.ndim==2 and a.shape[1]==4 and np.isfinite(a).all():
                return a
        except (ValueError,OSError,EOFError):
            pass
    if stem is not None:
        audio = resample_poly(stem,2000,rate)
    else:
        cmd = [ffmpeg,'-nostdin','-v','error','-i',str(src),'-vn','-ac','1',
               '-ar','2000','-f','f32le','pipe:1']
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
            chunks = []
            while not cancel.is_set():
                raw = proc.stdout.read(64000)
                if not raw:
                    break
                chunks.append(raw)
            if cancel.is_set():
                proc.kill()
                return None
            if proc.wait():
                return None
        audio = np.frombuffer(b''.join(chunks),'<f4')
    events = extract(audio,stem is not None,cancel)
    if not cancel.is_set():
        np.save(file,events)
        return events
