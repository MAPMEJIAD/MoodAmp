"""Install the optional worker separately from the Qt player."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / '.venv-demucs'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', action='store_true', help='Install the CUDA 11.8 build of PyTorch')
    parser.add_argument('--drums', action='store_true',
                        help='Include ADTOF (non-commercial CC BY-NC-SA 4.0) and OaF for the drummer')
    args = parser.parse_args()
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        parser.error('Use Python 3.11, 3.12 or 3.13 for the Demucs worker.')
    python = ENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.is_file():
        venv.create(ENV, with_pip=True)

    def run(*command):
        subprocess.run([str(python), *command], cwd=ROOT, check=True)

    build = 'cu118' if args.cuda else 'cpu'
    run('-m', 'pip', 'install', '--index-url', f'https://download.pytorch.org/whl/{build}',
        f'torch==2.7.1+{build}', f'torchaudio==2.7.1+{build}')
    run('-m', 'pip', 'install', 'demucs==4.0.1', 'numpy>=1.26,<2.4')
    run('-m', 'pip', 'check')
    run('-m', 'metal_girl.separation')
    # Transcription runs after the PyTorch worker exits, in the player's
    # analysis thread. Keep Classic usable without either model.
    if args.drums:
        player = ROOT / 'venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if not player.is_file():
            parser.error('Create the MoodAmp venv first (see README).')
        subprocess.run([player, '-m', 'pip', 'install', 'onnxruntime>=1.22,<2'], cwd=ROOT, check=True)
        subprocess.run([player, '-c', 'from metal_girl import drum_transcription as kit; '
                        'kit.download_weights(); kit.sessions(); print("ADTOF and OaF ready")'],
                       cwd=ROOT, check=True)
    run('-I', '-c', 'import torch, torchaudio, demucs.htdemucs; '
        'print("Demucs ready on", "CUDA" if torch.cuda.is_available() else "CPU")')


if __name__ == '__main__':
    main()
