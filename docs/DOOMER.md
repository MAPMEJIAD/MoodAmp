# Doomer on the bench

[Back to MoodAmp](../README.md) · [Music analysis](MUSIC_ANALYSIS.md)

## Play the scene

After completing the [Windows setup](../README.md#quick-start-on-windows), open `Start_MoodAmp.cmd` and select **Doomer**. Press **F2** to change scenes while listening. To go straight to the courtyard, double-click `Start_Doomer.cmd` in the project root or run this command in PowerShell.

```powershell
.\venv\Scripts\python.exe -m metal_girl --doomer
```

The player uses the prebuilt `mike.npz` animation. You can play music without Blender.

![Doomer playing guitar on a bench at sunset, with the amp and VHS overlay](screenshots/doomer-player.jpg)

[paths.py](../metal_girl/paths.py) defines the courtyard background as `YARD` and the interactive amp artwork as `RHYTHM_AMP`. OpenGL applies a single VHS effect to the background, musician and controls after drawing the scene. The date stamp reads July 1, 2005. To change it, edit `TAPE_DATE` in [vhs.py](../metal_girl/vhs.py). The panel clock shows system time. Pausing freezes the pose while the tape grain keeps moving.

[View a frame from the player](../assets/doomer/deliverables/yard_vhs.png). The original window recording, `yard_vhs.mp4`, is a local capture and is absent from this checkout.

### Watch the standalone preview

Open [doomer_preview.mp4](../assets/doomer/deliverables/doomer_preview.mp4) after pulling the Git LFS assets. The preview runs for 16 bars of 4/4 at 80 BPM, or 48 seconds at 1152 × 864 and 60 fps. [score.py](../tools/doomer3d/score.py) synthesizes a short backing track to check the strumming pattern.

Watch the eyes move toward the fretboard around 23 seconds and drop around 35 seconds. The music pauses around 39 seconds. The player skips this scripted break during normal playback. The preview and reference views use the player's OpenGL renderer with a separate evening background. Blender uses studio lighting.

## Edit the scene in Blender

The [deliverables folder](../assets/doomer/deliverables) contains the following files. The player loads its own animation data, so an exported scene or preview may show an earlier version of the performance.

| File | Contents |
| --- | --- |
| `doomer_rig.blend` | Seated bind pose with the skeleton visible and the bench and instrument hidden. |
| `doomer_guitar_scene.blend` | Static seated pose, guitar, bench, two cameras and studio lighting. Start manual edits from a copy of this scene. |
| `doomer_guitar_animated.blend` | Animated scene. Press Space to play frames 1–2880. The key at frame 2881 closes the loop. |
| `doomer_guitar.glb` | Geometry, textures and the baked `Courtyard` clip for other 3D applications. The rig controls stay in Blender. |
| `mike.npz` | Mesh buffers, four skinning weights per vertex, joint matrices and corrective shapes for the player. |
| `views/` | Ten reference frames, including a top view and a close-up of the pick. |
| `left_hand/` | Five close-up angles of the fretting hand and five positions covering frets 1–5. |
| `still.png` | Reference frame rendered in Cycles. |

The BLEND and GLB files include packed textures. The player reads the texture directories under `assets/doomer` directly, so keep them in place. The source file `assets/doomer/T_pose man/source/MikeAlger.fbx` retains the original T-pose and facial shapes. The exported rig uses the seated bind pose.

### Rig controls

1. Press **Alt+H** in the 3D viewport to reveal hidden objects. Select the `Doomer` armature and open **Object Properties → Custom Properties**. The **Controls** group contains hand and foot targets, elbow and knee pole targets, `Gaze`, instrument contact points and local targets.
2. Set **Left Arm IK**, **Right Arm IK**, **Left Leg IK** or **Right Leg IK** between 0 and 1. At 0, the rig plays the recorded forward kinematics (FK) channels. At 1, it follows the manual inverse kinematics (IK) targets.
3. To move the guitar, enable **Guitar control** and both arm IK controls. Move `Guitar_Root` within reach of both hands. The wrist targets use instrument coordinates. In **Pose Mode**, use the blue bones to adjust individual finger joints.
4. Enable **Follow gaze** to direct the eyes toward `Gaze`. Set it to 0 to use the recorded eye animation. `Gaze_Hand` follows the fretting hand's contact point on the neck.

`IK_LeftWrist` and `Pole_LeftForeArm` follow the recorded pose so the left hand keeps its grip when you enable **Left Arm IK**. Enable **Guitar control** as well for small instrument adjustments. The build excludes the `Bracelet` object and leaves the source FBX intact.

Left and right refer to the musician's perspective. In instrument space, X runs along the neck, −Y points from the strings toward the viewer and Z runs across the strings. All distances are in meters.

## Rebuild the scene

> **Before rebuilding**, check for `assets/doomer/compact_grip.npz`. The current Git checkout omits this correction file. The Blender build requires it, but playback uses the prebuilt `mike.npz`. The correction stores vertex indices and offsets for the original MikeAlger mesh plus joint positions for the four fretting fingers in neck coordinates. If you change the mesh topology, transfer the correction to the new mesh first.

Back up manual edits before rebuilding. The build replaces generated files. The original workflow used Blender 5.3.1, PySide6, NumPy, SciPy and FFmpeg. Run these commands in PowerShell from the project root, adjusting the Blender path if necessary.

```powershell
$blender = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $blender -b --factory-startup --python-exit-code 1 -P tools/doomer3d/build.py -- --check
.\venv\Scripts\python.exe -B -m tools.doomer3d.preview
.\venv\Scripts\python.exe -B -m tools.doomer3d.preview --movie
.\venv\Scripts\python.exe -B -m unittest discover -s tests
```

Both preview commands require OpenGL 3.3. Movie export also requires FFmpeg. Rebuild after changing animation settings.

- `--quick` writes a temporary bind pose to `bind_check.npz` and skips animation and Blender file export.
- `--check` also checks the character meshes against the guitar every fourth animation key.

### Check the export

```powershell
& $blender -b --factory-startup --python-exit-code 1 -P tools/doomer3d/verify.py
& $blender -b --factory-startup --python-exit-code 1 -P tools/doomer3d/check_hand.py
& $blender -b --factory-startup --python-exit-code 1 -P tools/doomer3d/hand_views.py
```

`verify.py` compares the exported animation with the player data. `check_hand.py` checks segment lengths, wrist angle, finger direction and order along the neck, and left-hand contact with the guitar on every frame. It checks finger intersections every fourth frame and tests IK switching and a small guitar movement in memory. `hand_views.py` renders ten close-ups in Cycles.

## How the performance works

- [config.py](../tools/doomer3d/config.py) sets tempo, frame rate, motion amplitudes, fret limits, state weights and feature switches. Allow at least 13 bars for the three gaze states. `STEP` is the number of frames between keys. Choose a frame count divisible by `STEP` for a seamless loop.
- [solve.py](../tools/doomer3d/solve.py) solves joint positions analytically while preserving bone lengths. It calculates both grips in instrument coordinates. The thumb and curled index finger hold the pick between their distal pads. The three free fingers move slightly as the wrist follows the forearm.
- [build.py](../tools/doomer3d/build.py) transfers weights from the T-pose, binds the seated character, fits the hat and shoe soles, builds the controls, bakes the animation and exports the results.
- [motion.py](../tools/doomer3d/motion.py) controls the strumming pattern, five chord shapes, finger release before shifts, head motion, breathing, sway and blinking. Gaze selection uses weighted states that fit the loop length. Change `SEED` for a different sequence. Counting eighth notes from zero, the pick strikes on 0, 2, 3, 5, 6 and 7. It clears the strings on 1 and 4.
- [mike.py](../metal_girl/mike.py) renders the musician. It starts at the base tempo, then uses the analyzed beat grid to time the performance and interpolates joint rotations with quaternions. Pausing holds the current frame. Seeking recalculates the pose. With no track loaded, Doomer stays in the resting pose.

## Limits

Chord shapes and muting are illustrative. The player does not transcribe notes or chords from the recording. The rig generates clothing, drawstring, breathing and arm movement procedurally. Contact regions, pose corrections, joint limits, skinning and triangle checks help control intersections on the source mesh. There is no full cloth simulation, so arbitrary edits can still cause clipping. After changing the guitar angle, seated pose or body proportions, rerun `--check` and inspect the reference views.
