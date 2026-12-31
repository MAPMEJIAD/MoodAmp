# MoodAmp

**One song, two places to hear it.** Play it under the stage lights with Charlie Rose or on a courtyard bench with Doomer.

MoodAmp is a Windows music player for your local library. A 3D guitarist moves to the beat while you control playback, volume and a 10-band equalizer from the face of a guitar amp.

| Charlie Rose · Gothic stage | Doomer · Summer evening |
| :--- | :--- |
| [![Charlie with a red guitar under stage lights, next to the amp controls](docs/screenshots/charlie-player.jpg)](docs/screenshots/charlie-player.jpg) | [![Doomer playing on a bench at sunset, with a vintage amp and VHS grain](docs/screenshots/doomer-player.jpg)](docs/screenshots/doomer-player.jpg) |
| Charlie plays rhythm guitar alongside Scarlet on bass and Roxy on drums. The trio moves independently and comes together on strong accents. Switch between a gothic stage with drum-driven lighting and a rehearsal studio. | Doomer strums along as the sun sets behind the apartment blocks. Pause the track and his hand freezes mid-stroke while the VHS grain keeps moving. |

Open **Start_MoodAmp.cmd** to choose a scene. During playback, press **F2** or click the **two-person button** next to the gear on the amp to switch scenes. Your playlist, playback position, pause state, volume and EQ carry over. Switching to Doomer turns off Charlie's camera control.

Try the same track in both scenes. The musicians follow the beat with animated strumming and chord patterns. The finger positions are illustrative.

## Quick start on Windows

Use Python 3.13, a graphics driver with OpenGL 3.3 support and a recent version of Git for Windows with Git LFS. This repository uses the SHA-256 object format. Put the folder containing `ffmpeg.exe` and `ffprobe.exe` on your `PATH`. The 3D scenes are ready to play without Blender.

Run these commands in PowerShell from the folder where you want to keep MoodAmp.

```powershell
git lfs install
git clone https://github.com/MAPMEJIAD/MoodAmp.git
cd MoodAmp
git lfs pull

py -3.13 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Double-click **Start_MoodAmp.cmd**. The player uses the `venv` folder created above. To skip the chooser, use **Start_Charlie.cmd** or **Start_Doomer.cmd**. Charlie’s dedicated launcher also sets a Windows high-performance GPU preference for its own executable.

<details>
<summary>Launch directly from PowerShell</summary>

Choose one of these commands to run the player with the standard Python executable.

```powershell
# Choose a character
.\venv\Scripts\python.exe -m metal_girl

# Charlie Rose
.\venv\Scripts\python.exe -m metal_girl --charlie

# Doomer
.\venv\Scripts\python.exe -m metal_girl --doomer
```

</details>

## Your first track

The interface is in Russian. The main controls are on the amp.

1. Click the **folder** to open one or more files. MoodAmp accepts MP3, FLAC, WAV, OGG, M4A, AAC, WMA and audio from MP4.
2. Click or drag the **progress bar** to jump to a riff. Use the **knob** for volume and the **toggle switch** to mute.
3. Move the ten **faders** from 31 Hz to 16 kHz, or open the **gear** to choose an EQ preset.
4. If the motion feels early, increase the **motion delay** in settings. If it feels late, decrease it. Look for the field measured in milliseconds. The range is ±500 ms.

Press **F8** to inspect rhythm analysis during playback. On the concert stage, **Своя пластика · общие акценты** lets the musicians follow their own parts between shared accents. On fast tracks, Charlie can move at half tempo so her headbangs stay in time.

## Concert assets

Git LFS supplies the runtime files for Scarlet (`assets/bass/scarlet.npz`), Roxy and her kit (`assets/drums/stage_kit.npz`), and Charlie’s hair (`assets/charlie/rouge_hair.npz`). Playback requires no Blender installation.

The optional builders in `tools/` use local source assets. To rebuild these files, provide the original Scarlet and bass folders under `assets/bass/`, the Blender scene at `assets/drums/drummer.blend`, or the hair archive at `assets/charlie/girl-red-and-white-hair.zip`. These inputs are excluded from the repository.

## Optional features

**Head tracking for Charlie.** Open the gear menu and select the camera checkbox below the diagnostics button. Run the three five-second calibration steps while seated. Stay still, nod normally, then try a stronger nod that feels comfortable. The camera worker runs locally.

**Instrument separation.** Classic mode analyzes the mix. For a closer look at the guitar and drums, install the optional Demucs worker from the project root.

```powershell
.\venv\Scripts\python.exe tools\setup_demucs.py
```

This downloads the model and installs the worker in `.venv-demucs`. Restart MoodAmp and select **Hybrid · Demucs** in **F8**. The worker separates instruments in the background while you hear the original mix through the EQ.

**Neural drum tracking for Charlie's stage.** For non-commercial use, add `--drums` to the setup command above. Add `--cuda` as well for a supported NVIDIA GPU. This installs ONNX Runtime in the player environment and downloads two checksum-verified models. Restart MoodAmp and select **Demucs + ADTOF + OaF** in **F8**. The first play starts with the existing analysis while the models work. Subsequent plays reuse the cached events. Switching back to Hybrid or Classic keeps those caches independent.

Demucs supplies a temporary 44.1 kHz drum stem. [ADTOF Frame_RNN](https://huggingface.co/thebluescreen/adtof-drums-onnx) by Zehren, Alunno and Bientinesi (CC BY-NC-SA 4.0) detects attacks. [Magenta Onsets and Frames](https://huggingface.co/thebluescreen/oaf-drums-onnx) by Callender, Hawthorne and Engel (Apache 2.0) helps estimate velocity and distinguish crash from ride. Both ONNX conversions are by thebluescreen. Hi-hat openness is estimated from high-frequency decay. The F8 meters show detected hits over the last 160 ms, including hits the two hands cannot physically play together. Playback stays offline. The cache stores analysis data only.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| A character fails to load after cloning | Run `git lfs pull` in the project folder. The models and animation data use Git LFS. |
| Playback fails or the duration is missing | Run `ffmpeg -version` and `ffprobe -version` in the same terminal. Restart the terminal or IDE after changing `PATH`. |
| A launcher cannot find Python | Check that `venv\Scripts\python.exe` exists in the project folder. The optional Demucs environment is separate. |

## Under the hood

MoodAmp uses Python, PySide6 and OpenGL for the player and scenes, FFmpeg for decoding, and NumPy, SciPy and sounddevice for audio processing and playback.

- [How the music analysis works](docs/MUSIC_ANALYSIS.md)
- [Doomer rig, animation and Blender workflow](docs/DOOMER.md)
