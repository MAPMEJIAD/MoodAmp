"""Optional local separation. Only the worker requires PyTorch and Demucs."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.request import urlopen

import numpy as np

MODEL = 'htdemucs_6s'
SOURCES = ('guitar', 'drums', 'bass', 'vocals', 'other', 'piano')
SHA256 = '34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd'
CACHE = Path(os.getenv('LOCALAPPDATA') or Path.home()) / 'SonyEqualizer'
WEIGHTS = CACHE / 'models' / '5c90dfd2-34c22ccb.th'
WORKER = Path(__file__).resolve().with_name('demucs_worker.py')
ENV = WORKER.parent.parent / '.venv-demucs'
PYTHON = ENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def available():
    return PYTHON.is_file() and WEIGHTS.is_file()


def download_weights():
    """Explicit installation only. Playing a song never uses the network."""
    if WEIGHTS.is_file():
        with WEIGHTS.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() == SHA256:
                return
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    url = 'https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/' + WEIGHTS.name
    with urlopen(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError('HTDemucs checksum mismatch')
    with tempfile.TemporaryDirectory(dir=WEIGHTS.parent) as tmp:
        part = Path(tmp) / WEIGHTS.name
        part.write_bytes(data)
        os.replace(part, WEIGHTS)


def separate(ffmpeg, path, rate, samples, cancel, report, drum_path=None):
    """Return aligned mono tracks and the device actually used, or None on cancel."""
    decode = [ffmpeg, '-nostdin', '-v', 'error', '-i', str(path), '-vn',
              '-ac', '2', '-ar', '44100', '-f', 'f32le', 'pipe:1']
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    with tempfile.TemporaryDirectory(prefix='charlie-') as tmp:
        output = Path(tmp) / 'stems.f32'
        log = Path(tmp) / 'worker.log'
        command = [str(PYTHON), '-I', '-B', str(WORKER), str(WEIGHTS), SHA256,
                   str(output), str(rate), ','.join(SOURCES)]
        if drum_path is not None:
            command.append(str(drum_path))
        device_used = 'Demucs'
        fallback = False
        report('Demucs · загрузка модели')
        with subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              creationflags=flags) as audio, log.open('wb') as stdout:
            try:
                with subprocess.Popen(command, stdin=audio.stdout, stdout=stdout,
                                      stderr=subprocess.STDOUT, creationflags=flags) as worker:
                    audio.stdout.close()
                    try:
                        with log.open(encoding='utf-8', errors='replace') as progress:
                            while worker.poll() is None:
                                if cancel.wait(.15):
                                    return None
                                for line in progress:
                                    device, _, count = line.strip().partition(' ')
                                    if device in ('CUDA', 'CPU', 'CPU_FALLBACK') and count.isdigit():
                                        fallback |= device == 'CPU_FALLBACK'
                                        device_used = ('Demucs · CPU (после сбоя CUDA)' if fallback
                                                       else f'Demucs · {device}')
                                        percent = min(99, 100 * int(count) // samples)
                                        report(f'{device_used} · {percent}%')
                    finally:
                        if worker.poll() is None:
                            worker.kill()
                if worker.returncode:
                    message = log.read_text(encoding='utf-8', errors='replace').strip()
                    raise RuntimeError(message.splitlines()[-1] if message else 'Worker stopped')
                if audio.wait(timeout=5):
                    raise RuntimeError('FFmpeg failed')
            finally:
                if audio.poll() is None:
                    audio.kill()
        tracks = np.fromfile(output, dtype='<f4').reshape(-1, len(SOURCES))
        if abs(len(tracks) - samples) > rate // 10 or not np.isfinite(tracks).all():
            raise ValueError('Invalid Demucs output')
        return tracks, device_used


if __name__ == '__main__':
    download_weights()
    print(f'{MODEL} OK: {WEIGHTS}')
