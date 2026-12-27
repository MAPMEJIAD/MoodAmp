# How MoodAmp follows the music

[Back to MoodAmp](../README.md) · [Doomer animation](DOOMER.md)

MoodAmp analyzes the recording in the background. It estimates beats and bars, looks for changes in guitar and drum patterns, and uses those cues to time the 3D performance. The equalizer affects what you hear. It leaves the analysis signal unchanged.

## Choose an analysis mode

Press **F8** to open the rhythm monitor. You can switch modes during playback.

| Mode | What the analyzer hears |
| --- | --- |
| **Classic** | The full mix and, if available, a separate guitar recording next to the track. For `Song.flac`, name the guitar file `Song.guitar.wav`. |
| **Hybrid · Demucs** | The Classic beat grid is available while a background process separates guitar, drums, bass, vocals, other instruments and piano. Once it finishes the track, the player switches to the refined grid. |

Both modes play the original recording through your EQ settings. If the model is installed and there is no saved preference, Hybrid is the default. MoodAmp remembers your next selection.

The monitor shows the processing device and progress. After separation, it shows the current levels of all six stems beneath the mode selector. These are RMS levels in dBFS calculated from 11 kHz mono analysis signals. The display bottoms out at −100 dBFS.

### Set up Hybrid on Windows

Classic uses the [standard player setup](../README.md#quick-start-on-windows). To add Hybrid, run the installer once from the project root using 64-bit Python 3.11–3.13. For a CUDA installation, run the following command.

```powershell
.\venv\Scripts\python.exe tools\setup_demucs.py --cuda
```

For CPU processing, omit `--cuda`. The installer creates `.venv-demucs`, installs [PyTorch](https://pytorch.org/get-started/previous-versions/) and Demucs, downloads the model weights and verifies their SHA-256 checksum. Installation requires internet access. After setup, start the player as usual with `Start_Charlie.cmd`.

### How Hybrid works

[separation.py](../metal_girl/separation.py) streams stereo audio from FFmpeg to [demucs_worker.py](../metal_girl/demucs_worker.py). [HTDemucs 6s](https://github.com/facebookresearch/demucs) runs locally in 7.8-second windows with one second of overlap. The worker uses the CPU when CUDA is unavailable.

Switching tracks, stopping playback or selecting Classic cancels the current separation job. Pausing lets it finish.

[rhythm.py](../metal_girl/rhythm.py) combines three sources of timing information.

- **Guitar.** The guitar signal helps estimate pick attacks, chord duration and distortion. A user-supplied `.guitar.wav` file takes priority over the separated guitar stem.
- **Drums.** Drum attacks and low-frequency energy help locate beats and kick hits. The full mix contributes more when the drums go quiet.
- **Full mix.** Overall energy and musical stops come from the complete recording.

Demucs separates instruments. The beat tracker and hit classifier use heuristics. Dense distortion can cause separation errors. Switch back to Classic to compare the two grids.

Windows stores the weights in `%LOCALAPPDATA%\SonyEqualizer\models` and the beat grids in `%LOCALAPPDATA%\SonyEqualizer\beats`. Classic and Hybrid use separate cache files. The worker discards the six temporary audio channels after processing. Later playback can reuse the saved grid and stem levels. If the model is missing or separation fails, the player keeps the Classic grid.

## Read the rhythm monitor

Click the diagnostics button in settings or press **F8** in the main window. The monitor refreshes every 80 ms. In Charlie's scene, the first line identifies the musical section, movement, fretting pose and stance. The last line explains the current reaction or why a deep bend was skipped.

| Reading | Meaning |
| --- | --- |
| Bar and beat | Bar 1 starts at the first estimated downbeat. Earlier audio is the pickup. The fractional part of a beat measures progress toward the next one. |
| BPM | The movement tempo. On fast tracks Charlie may move at half the song tempo. |
| Beat shift | The timing correction in milliseconds relative to the nearest unadjusted beat. A positive value delays the accent. The manual motion delay is independent of this correction. |
| Kick-driven nods | `DeepMotion.wave` controls the nod cycle during the hold and ascent. |
| Bend angle | The combined torso rotations, excluding the neck. |
| Energy, heaviness and distortion | Relative signal features. Only the six stem meters use dBFS. These scores do not represent recognition probabilities. |

## How Charlie Rose moves

### Playback, stance and variation

**Pause** preserves the current frame, finger positions, facial expression and hair velocity. When you seek while paused, `CharacterView.on_seek` in [stage.py](../metal_girl/stage.py) places Charlie at the requested time. If the full beat grid arrives later, the player refreshes the pose. **Stop** returns her to the starting position.

The **stance** selector in F8 offers automatic changes, one foot on the amp, or both feet together. Automatic mode usually changes stance every 8–12 bars. A long quiet section can bring a step forward. A deep bend delays the step until Charlie stands back up. Both stances support the full movement set. The player remembers your choice.

`stage.variation` arranges four- and eight-bar phrases in a 32-bar cycle. `stage.gestures` blends accents over the first beat of each new phrase. Quiet passages alternate between head turns, nods with brief eye closures, weight shifts and shoulder movement. Riffs use regular, shortened, sideways and double accents. The bar number determines the variation, so seeking to the same bar gives the same choice.

### Find the entrance to a riff

`rhythm.deep_windows` refines the start of a bend within an already heavy passage. It checks possible bar boundaries up to three bars ahead. At each boundary, it compares two bars on either side using kick and broadband attacks placed on a sixteenth-note grid.

To move the entrance, the pattern must change more than ordinary bar-to-bar variation, the number of accents must fall, and either the chords must last longer or the energy must drop. Weak evidence leaves the original entrance in place. The monitor shows a riff lead-in while Charlie waits.

### Distinguish a repeating riff from a breakdown

`rhythm.held_riffs` compares kicks, broadband attacks and estimated pick strokes in sixteenth-note slots. It looks up to four bars in each direction and requires a phrase at least four bars long. If the breakdown label disappears but the pattern continues, Charlie holds the movement. The detector can bridge up to two less distinct bars while the guitar remains audible, the passage stays heavy and the tempo stays stable.

`rhythm.breakdowns` requires at least two consecutive bars that meet all of the following conditions.

| Feature | Required value per bar |
| --- | --- |
| Matching kick and guitar attacks | 2–5, with the guitar onset between 80 ms before and 100 ms after the kick |
| Heaviness | At least 0.53 |
| Distortion estimate | At least 0.46 |
| Attack rate | At most 4.2 attacks per second |
| Guitar activity | At least 23% of the bar |
| Chord spacing | Distinct gaps between chords |

The detector excludes bars already scheduled for a full deep bend. A breakdown label can help confirm a repeating phrase. Outside a hold, Charlie marks individual hits with a small nod, a knee bounce and a strum while her torso sways. With no separate guitar signal, Classic estimates guitar activity from the mix, which can produce false detections.

### Plan a bend and recovery

[DeepMotion](../metal_girl/performance.py) tracks preparation, descent, the bent headbang, ascent and recovery. Each phrase has a planned entry and exit. A new kick can time a nod without restarting the torso bend.

| Movement | Entry | Hold and return |
| --- | --- | --- |
| **Deep Headbang** on a repeating riff | One bend of about 42° over one beat | Charlie stays low, nods and flexes her knees. She rises at the end of the phrase or at the hold limit set in F8. |
| **Deep Heavy Headbang** on a sustained slow riff | A two-beat descent by default | The default hold limits are 2–8 bars. After the minimum hold, a weakening riff can trigger an earlier rise. |

Both movements use a 12-beat ascent by default. A scheduled slow bend takes priority over a repeating riff. In Hybrid, two adjacent four-bar phrases can form one long bend. If the first phrase falls within six beats of the previous ascent ending, Charlie can enter on the second confirmed phrase. She avoids another sharp bend during the same hold.

### Follow the drums

`DeepMotion._align` searches within 18% of the shorter neighboring beat interval. When at least three attack offsets agree within 32 ms and at least one is a kick, the tracker applies 84% of a kick correction or 48% of a broadband correction. A lone kick contributes 20%. Isolated broadband transients leave the grid unchanged. Deep bends retain their own nod cycle.

### React to silence inside a song

`rhythm.musical_stops` looks for at least 0.30 seconds of near silence between audible passages. Its RMS threshold is 4.5% of the track's 85th percentile, with a floor of 0.0004. Charlie stops strumming, lifts her head and accents the first stroke when the music returns. If the guitar drops out while the band continues, the detector leaves playback motion active.

### Beat grid data

`rhythm.beat_map` stores the musical stop, restart, breakdown, individual accent and broadband attack peaks in rows 20–24, respectively. Hybrid adds six stem RMS channels in rows 25–30. An incompatible cache entry triggers a new analysis on the first play. Subsequent plays reuse the saved result.

## Historical reference

The sections below describe the original analyzer and the first Deep implementation. They preserve the original thresholds and timing for comparison. For the current animation, see [Plan a bend and recovery](#plan-a-bend-and-recovery).

### Original playback and analysis pipeline

In [audio.py](../metal_girl/audio.py), `AudioEngine` started two independent FFmpeg decoders. Playback used sounddevice at 44,100 Hz in stereo, with blocks of 1,024 samples. The `_audio_callback` method calculated the output delay as `outputBufferDacTime − currentTime`. The `audible_position` method used a monotonic clock to interpolate within the buffered audio. The player subtracted the manual SYNC offset from that position. The spectrum display's FFT and the EQ settings had no effect on the background analysis.

`AudioEngine._analyze` called `rhythm.analyze` in a separate thread. It decoded the source file to 11,000 Hz mono in six-second chunks, carrying the unused tail into the next chunk. The analyzer published a preliminary grid after the first 12 seconds and a complete grid after decoding the track. The cache key included the analysis version, file path, size and modification time. The original implementation used NumPy and SciPy without neural networks, source separation or note recognition.

### Feature extraction and beat tracking

The original [rhythm.py](../metal_girl/rhythm.py) pipeline used the following steps.

1. **Measure spectral changes.** `features` applied a 512-sample Hann window every 110 samples. The hop was 10 ms and the FFT bin width was 21.48 Hz. It kept the positive difference between successive values of `log(1 + 5 × FFT magnitude)`. The bass onset signal averaged bins 2–7. The broadband onset signal averaged bins 8–179. Additional features included RMS, the magnitude norm over bins 2–5 and the ratio of geometric to arithmetic mean magnitude over bins 10–124, with a 0.001 offset.
2. **Normalize attacks.** `beat_map` subtracted a 250 ms moving average from each onset signal. It divided the positive residual by 0.015 plus its four-second mean and capped the result at 4. A Gaussian filter with σ = 11.5 ms smoothed a blend of 55% bass and 45% broadband onsets.
3. **Estimate local tempo.** Every two seconds, the analyzer computed normalized autocorrelation over up to five seconds on either side. For a period `L` of 40–88 hops, the score was `AC(L) + 0.55 AC(2L) + 0.25 AC(3L) − 0.23 ln²(L/55)`. The period-change penalty was `6 × abs(ln(L1/L2))`. Dynamic programming selected the best sequence.
4. **Place beats and bars.** A second pass considered beat intervals `D` of 28–90 hops. It added onset strength plus 0.08 and subtracted `32 ln²(D/L)`. Beat positions shifted by half an FFT window. To choose the downbeat, the tracker compared four possible phases across the whole recording. Each accent combined the pulse and 0.55 times the bass signal smoothed with σ = 20 ms. The highest total won. This assumed a single 4/4 meter throughout the track and could yield a movement tempo at half the musical tempo.
5. **Estimate energy and activity.** Energy used RMS smoothed with σ = 240 ms. Its lower bound was 0.75 times the 15th percentile and its upper bound was the 90th percentile, with a minimum span of 0.005. Activity used RMS smoothed with σ = 70 ms, a threshold of 0.0003 and a span of 0.004. Both values were clipped to 0–1. Density was the 1.2-second average of normalized broadband attacks.
6. **Locate kicks.** `arrangement` weighted each bass attack by how far the low-frequency level rose above its 550 ms average. The denominator included a 0.4 offset and the multiplier was limited to 0–3. `find_peaks` used a height of 1.1, a prominence of 0.85 and a minimum spacing of 370 ms. Each nod began 190 ms before the hit and finished 270 ms after it. Kick confidence used the mean nod envelope over 1.75 seconds, multiplied by 9, capped at 1 and smoothed with σ = 180 ms. The remaining weight went to a 1 Hz sine wave.

### Original section labels

`arrangement` averaged density, texture and sustained energy over the current and previous bars. To measure repetition, it sampled a bass onset pattern at 16 points per bar with σ = 40 ms, centered and normalized it, then took the largest dot product against the previous eight patterns.

The original heaviness score combined four terms.

```text
heaviness = 0.48 × bar energy
          + 0.22 × min(1, texture × 2.7)
          + 0.18 × min(1, density × 1.6)
          + 0.12 × max(0, repetition)
```

The classifier applied these rules in order and held a new mode for at least two bars. The labels described the movement style. The classifier did not detect vocals separately.

1. **Intro.** Keep the intro while energy stays below 0.16 and the low end stays below its median.
2. **Early build.** Before bar index 20, move from intro or build to build if energy is below 0.64.
3. **Verse.** After a heavy section, use a threshold of 0.82 times median energy. Otherwise use 0.88. A second route to verse requires all three conditions together. Texture must fall below 0.97 times its median in a verse or 0.925 elsewhere, the low end must exceed 1.18 times its median, and density must stay below 1.08 times its median.
4. **Build.** Choose a build if energy rises by more than 0.13 while heaviness stays below 0.74.
5. **Riff or instrumental.** Enter a riff above 0.72 heaviness or keep it above 0.61. Within a heavy passage, choose instrumental if density exceeds 1.11 times its median and repetition is below 0.8. Otherwise, insufficient heaviness falls back to verse.

### Original pose timing

`CharacterView.music` in [stage.py](../metal_girl/stage.py) sampled envelopes at 50 Hz, interpolated beat position and averaged BPM across up to five neighboring intervals. A 16 ms timer called `CharacterView.animate`, which advanced motion using elapsed audio time.

| Parameter | Original setting |
| --- | --- |
| Speed smoothing | 0.22 s |
| Phase correction limit | ±0.65 beats/s |
| Activity, energy and nod smoothing | 0.13 s, 0.32 s and 0.042 s |
| Bend weights for intro, build, verse, riff and instrumental | 0, 0.2, 0.04, 1 and 0.78, smoothed over 0.52 beats |
| `bow` | One beat down and 2.45 beats back up |
| `steps` and `leg` | A four-bar stepping pattern with two-segment inverse kinematics |
| Strumming | Two cycles per beat during riffs and instrumental sections up to 147 BPM, one cycle otherwise |
| Hair spring | Stiffness 175, damping 16 and a maximum integration step of 8 ms |

### First Deep Heavy Headbang implementation

`rhythm.deep_plan` examined 16-beat windows on the complete grid. It combined the spectral norms of the 129–945 Hz and 945–3,223 Hz bands using their geometric mean. The sustain threshold was 44% of the 80th percentile, with a minimum of 0.08. Between attack peaks in bins 9–107, the analyzer measured the time above that threshold. Sustain was the duration-weighted mean of these intervals. The distortion estimate combined spectral flatness with the upper-to-middle band ratio. In a full mix, guitar, bass, cymbals and vocals could all affect the estimate.

The preliminary grid could not trigger Deep. The complete grid needed four consecutive heavy bars that met these conditions.

| Feature | Threshold |
| --- | --- |
| Tempo | At most 102 BPM, with a spread of at most 9 BPM across the window |
| Heaviness | At least 0.61 in each bar |
| Guitar attack rate | At most 3.6 attacks/s in each bar, averaging at least 0.32 attacks/s across the window |
| Sustain | At least 0.36 s in each bar |
| Time above the chord threshold | At least 57% of each bar |
| Distortion score | At least 0.49 in each bar |
| Kick count | 1–6 in the first bar and in at least two of the remaining three bars |

Selected windows did not overlap. In the first version of `stage.deep_curve`, the pelvis reached maximum tilt four beats after the phrase began. The return ended at beat 16. The lower back, chest and head followed with delays of 0.12, 0.24 and 0.38 beats.

The phrase start anchored the animation. Seeking reconstructed the destination pose. If the full analysis arrived late, Charlie skipped the missed entry to avoid snapping forward. Pelvis, lumbar and chest rotations added up to 86°, with up to 14° more at the neck. The collision limits used approximate body volumes and the guitar plane. They did not simulate contact between individual triangles. The monitor displayed the torso angle without the neck.
