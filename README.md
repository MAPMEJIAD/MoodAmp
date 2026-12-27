# MoodAmp

**One song, two places to hear it.** Play it under the stage lights with Charlie Rose or on a courtyard bench with Doomer.

MoodAmp is a Windows music player for your local library. A 3D guitarist moves to the beat while you control playback, volume and a 10-band equalizer from the face of a guitar amp.

| Charlie Rose · Gothic stage | Doomer · Summer evening |
| :--- | :--- |
| [![Charlie with a red guitar under stage lights, next to the amp controls](docs/screenshots/charlie-player.jpg)](docs/screenshots/charlie-player.jpg) | [![Doomer playing on a bench at sunset, with a vintage amp and VHS grain](docs/screenshots/doomer-player.jpg)](docs/screenshots/doomer-player.jpg) |
| Charlie nods through quieter passages and leans into heavy riffs. Switch between a gothic stage with drum-driven lighting and a rehearsal studio. | Doomer strums along as the sun sets behind the apartment blocks. Pause the track and his hand freezes mid-stroke while the VHS grain keeps moving. |
| `Start_Charlie.cmd` | `Start_Doomer.cmd` |

You choose the scene when you launch the player. Try the same track in both. The musicians follow the beat with animated strumming and chord patterns. The finger positions are illustrative.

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

Double-click **Start_Charlie.cmd** or **Start_Doomer.cmd**. Both launchers use the `venv` folder created above. Charlie’s launcher also sets a Windows high-performance GPU preference for its own executable.

<details>
<summary>Launch directly from PowerShell</summary>

Choose one of these commands to run the player with the standard Python executable.

```powershell
# Charlie Rose
.\venv\Scripts\python.exe -m metal_girl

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

Press **F8** to inspect rhythm analysis during playback. On fast tracks, Charlie can move at half tempo so her headbangs stay in time.

## Optional features

**Head tracking for Charlie.** Open the gear menu and select the camera checkbox below the diagnostics button. Run the three five-second calibration steps while seated. Stay still, nod normally, then try a stronger nod that feels comfortable. The camera worker runs locally.

**Instrument separation.** Classic mode analyzes the mix. For a closer look at the guitar and drums, install the optional Demucs worker from the project root.

```powershell
.\venv\Scripts\python.exe tools\setup_demucs.py
```

This downloads the model and installs the worker in `.venv-demucs`. Restart MoodAmp and select **Hybrid · Demucs** in **F8**. The worker separates instruments in the background while you hear the original mix through the EQ.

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
