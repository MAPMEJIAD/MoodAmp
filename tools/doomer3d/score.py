"""An original guide track, 4/4. The preview needs no external recording."""
import wave
import numpy as np
from scipy.signal import butter,sosfilt
from . import config as c

def demo(path,pause):
    sr=44100
    rng=np.random.default_rng(c.SEED)
    bar=240./c.BPM
    total=round(sr*bar*c.BARS)
    signal=np.zeros((total,2))
    t=np.arange(int(2.4*sr))/sr
    progression=[(40,47,52,55,59,64),(36,48,52,55,59,64),(43,47,50,55,59,67),
                 (38,45,50,54,57,64),(40,47,52,55,59,64),(36,48,55,59,62,64),
                 (38,45,50,54,57,62),(40,47,52,55,59,64)]
    cache={}
    def string(note):
        if note not in cache:
            f=440*2**((note-69)/12)
            y=np.zeros_like(t)
            for k in range(1,14):
                freq=f*k*np.sqrt(1+.000021*k*k)
                y+=np.sin(np.pi*2*freq*t+.12*k)*np.sin(.56*k)*np.exp(-t*(1.63+.52*k))/k**.93
            cache[note]=y*(1-np.exp(-t*1120))*np.clip((2.4-t)*11,0,1)
        return cache[note]
    def add(at,v,volume,pan=0.):
        i=round(at*sr)
        n=min(len(v),total-i)
        if n>0:signal[i:i+n]+=v[:n,None]*volume*np.array([1-pan,1+pan])
    for i in range(c.BARS):
        notes=progression[i%len(progression)]
        for slot,gain in enumerate([1.,0.,.75,.52,0.,.59,.78,.46]):
            start=(i+slot/8.)*bar
            if gain==0 or pause-.02<=start<pause+1.6*bar:continue
            chord=notes[1:] if slot%2==0 else notes[-3:][::-1]
            for k,n in enumerate(chord):
                add(start+.01*k,string(n),gain*rng.uniform(.8,1.05),.13*np.sin(k))
            if slot in (0,6):
                f=440*2**((notes[0]-69)/12)
                add(start,np.sin(2*np.pi*f*t)*np.exp(-1.85*t)*(1-np.exp(-110*t)),gain*1.07)
        if i not in (12,13,14):
            for k,n in enumerate((notes[-1],notes[-2]+5,notes[-1]+7)):
                add(i*bar+(.25+.125*k)*bar,string(n),.13+.20*(i%4==2),.34)
    for lag,weight in ((.282,.156),(.379,.102),(.563,.087),(.81,.057)):
        d=round(sr*lag)
        signal[d:]+=weight*signal[:-d,::-1]
    signal=sosfilt(butter(2,5350,fs=sr,output='sos'),signal,axis=0)
    signal=np.tanh(signal*.61)
    signal[-sr//3:]*=np.linspace(1,0,sr//3)[:,None]
    with wave.open(str(path),'wb') as out:
        out.setparams((2,2,sr,0,'NONE',''))
        out.writeframes((signal*28600).astype('<i2').tobytes())
