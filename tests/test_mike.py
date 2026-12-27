"""Checks for the generated Mike performance independent of audio devices and Qt."""
import json
import struct
import unittest
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[1] / "assets/doomer/deliverables"


@unittest.skipUnless((OUT / "mike.npz").is_file(), "Build the Mike scene first")
class PerformanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(OUT / "mike.npz", allow_pickle=False) as data:
            cls.names = list(data["names"])
            cls.frames = data["poses"]
            cls.live = data["live"]
            cls.blink = data["blink"]
            cls.breath = data["breath"]
            cls.rate = float(data["fps"]) / float(data["step"])
            cls.pause = float(data["pause"])
            cls.bpm = float(data["bpm"])

    def test_loop_is_closed_and_rigid(self):
        for clip in (self.frames, self.live):
            self.assertTrue(np.isfinite(clip).all())
            np.testing.assert_allclose(clip[0], clip[-1], atol=1e-5)
            rot = clip[:, :, :3, :3]
            np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-5)
            np.testing.assert_allclose(clip[:, self.names.index("Guitar_Root")],
                                       np.broadcast_to(np.eye(4), clip[:, 0].shape), atol=1e-5)

    def test_strum_pivots_at_the_elbow(self):
        for clip in (self.frames, self.live):
            # In bind space the fixed upper arm shares the chest transform.
            chest = clip[:, self.names.index("Chest")]
            for name in ("RightShoulder", "RightArm"):
                np.testing.assert_allclose(clip[:, self.names.index(name)], chest, atol=1e-5)
            # Remove torso sway and measure vertical swing in the front view.
            forearm = clip[:, self.names.index("RightForeArm"), :3, :3]
            local = chest[:, :3, :3].transpose(0, 2, 1) @ forearm
            self.assertGreater(float(np.ptp(local[:, 2, 0])), .15)

    def test_stillness_in_preview_only(self):
        k = self.names.index("Guitar_Pick")
        first = round((self.pause + .6) * self.rate)
        last = round((self.pause + 2.4) * self.rate)
        demo = self.frames[first:last, k]
        live = self.live[first:last, k]
        self.assertLess(float(np.max(np.ptp(demo, axis=0))), 1e-4)
        self.assertGreater(float(np.max(np.ptp(live, axis=0))), .12)

    def test_live_pick_grip_and_wrist_follow_through(self):
        # Inverse blade motion removes the swing, leaving just the motion
        # relative to the grip. The two distal phalanges stay on the blade.
        blade = self.live[:, self.names.index("Guitar_Pick")]
        inverse = np.linalg.inv(blade)
        def relative(name):
            return inverse @ self.live[:, self.names.index(name)]

        for name in ("RightHandIndex3", "RightHandThumb3"):
            local = relative(name)
            np.testing.assert_allclose(local, np.broadcast_to(local[0], local.shape),
                                       atol=1e-5, err_msg=name)
        for finger in ("Middle", "Ring", "Pinky"):
            rotation = relative("RightHand" + finger + "3")[:, :3, :3]
            self.assertGreater(float(np.ptp(rotation, axis=0).max()), .01)
        forearm = relative("RightForeArm")[:, :3, :3]
        self.assertGreater(float(np.ptp(forearm, axis=0).max()), .25)

    def test_facial_and_hand_motion(self):
        self.assertGreater(float(np.ptp(self.blink)), .5)
        self.assertGreater(float(np.ptp(self.breath)), .5)
        for n in ("LeftHand", "LeftHandRing2", "RightHand", "Head", "RightEye"):
            self.assertGreater(float(np.max(np.ptp(self.frames[:, self.names.index(n)], axis=0))), .025, n)

    def test_glb_duration_and_morphs(self):
        with (OUT / "doomer_guitar.glb").open("rb") as f:
            self.assertEqual(f.read(4), b"glTF")
            f.seek(12)
            length, = struct.unpack("<I", f.read(4))
            self.assertEqual(f.read(4), b"JSON")
            doc = json.loads(f.read(length))
        clip, = doc["animations"]
        duration = max(doc["accessors"][s["input"]]["max"][0] for s in clip["samplers"])
        self.assertAlmostEqual(duration, (len(self.frames)-1) / self.rate, places=4)
        self.assertEqual(len(doc["skins"][0]["joints"]), len(self.names))
        paths = [k["target"]["path"] for k in clip["channels"]]
        self.assertGreaterEqual(paths.count("weights"), 2)
        self.assertTrue(all("bufferView" in image for image in doc["images"]))
