"""Isolated Demucs process. stdin is stereo f32 PCM from the player's FFmpeg."""
from contextlib import nullcontext
from fractions import Fraction
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import torch
from demucs.htdemucs import HTDemucs
from demucs.states import load_model
from torchaudio.transforms import Resample


def load_network(checkpoint, digest):
    if hashlib.file_digest(checkpoint, 'sha256').hexdigest() != digest:
        raise ValueError('HTDemucs checksum mismatch')
    checkpoint.seek(0)
    with torch.serialization.safe_globals([HTDemucs, Fraction]):
        package = torch.load(checkpoint, map_location='cpu', weights_only=True)
    return load_model(package).eval()


@torch.inference_mode()
def separate(network, stream, output, rate, sources, device, drum_out=None):
    # Use the network's training window. Overlap one second to keep transients
    # at boundaries intact without retaining the whole track in RAM or VRAM.
    sr = network.samplerate
    segment = int(network.segment * sr)
    step = segment - sr
    assert sr == 44100 and step * rate % sr == 0
    stride = step * rate // sr
    order = [network.sources.index(name) for name in sources]
    downsample = Resample(sr, rate)
    fade = torch.linspace(0, 1, rate)
    window = b''
    # Keep the cymbal spectrum above 5.5 kHz for the optional kit model.
    drum_idx = sources.index('drums')
    drum_fade = torch.linspace(0, 1, sr)
    drum_tail = None
    tail = None
    written = 0

    while True:
        fresh = stream.read(segment * 8 - len(window))
        if not fresh:
            if tail is not None:
                output.write(tail.T.contiguous().numpy().tobytes())
            if drum_tail is not None:
                drum_out.write(drum_tail.numpy().tobytes())
            break
        window += fresh
        mix = torch.from_numpy(np.frombuffer(window, '<f4').copy()).reshape(-1, 2).T
        ref = mix.mean(0)
        std = ref.std(unbiased=False).clamp_min(1e-5)
        normalized = (mix - ref.mean()) / std

        def predict():
            estimates = network.to(device)(normalized[None].to(device))[0]
            return estimates.mean(1).cpu()[order] * std

        try:
            stems = predict()
        except RuntimeError:
            if device == 'cpu':
                raise
            device = 'cpu'
            print('CPU_FALLBACK', written, flush=True)
            stems = predict()

        part = downsample(stems)
        if not torch.isfinite(part).all():
            raise ValueError('Non-finite model output')
        if tail is not None:
            part[:, :rate] = torch.lerp(tail, part[:, :rate], fade)
        final = len(window) < segment * 8
        if drum_out is not None:
            drum = stems[drum_idx]
            if drum_tail is not None:
                drum[:sr] = torch.lerp(drum_tail, drum[:sr], drum_fade)
            drum_out.write((drum if final else drum[:step]).numpy().tobytes())
            drum_tail = drum[step:].clone()
        ready = part if final else part[:, :stride]
        output.write(ready.T.contiguous().numpy().tobytes())
        written += ready.shape[1]
        print(device.upper(), written, flush=True)
        if final:
            break
        tail = part[:, stride:]
        window = window[step * 8:]


def main():
    checkpoint, digest, destination, rate, names, *extra = sys.argv[1:]
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device.upper(), 0, flush=True)
    with Path(checkpoint).open('rb') as weights:
        network = load_network(weights, digest)
    drums = Path(extra[0]).open('wb') if extra else nullcontext()
    with Path(destination).open('wb') as output, drums as drum_out:
        separate(network, sys.stdin.buffer, output, int(rate), names.split(','), device, drum_out)


if __name__ == '__main__':
    main()
