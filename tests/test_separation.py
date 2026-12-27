"""The Classic player and these tests do not require PyTorch or a GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np

from metal_girl import rhythm, separation
from metal_girl.performance import DeepMotion


class PhraseTest(unittest.TestCase):
    def test_cooldown_does_not_discard_a_later_confirmed_phrase(self):
        windows = [(0, 16), (32, 64)]
        motion = DeepMotion()
        motion.phrase_starts = {0, 32, 48}
        entries = []
        for beat in np.arange(-3., 63., .05):
            previous = motion.state
            motion.update(beat, windows, True, True, False)
            if motion.state == 'DESCEND' and motion.state != previous:
                entries.append(motion.start)
        self.assertEqual(entries, [0, 48])
        motion.update(54, windows, True, True, True)
        self.assertEqual((motion.start, motion.state), (48, 'BENT_HEADBANG'))
        # No second bow on a continuous riff, or on an unconfirmed phrase.
        motion.update(54, windows, True, True, True, {32})
        self.assertEqual(motion.state, 'NORMAL')
        motion.phrase_starts = frozenset()
        motion.update(54, windows, True, True, True)
        self.assertEqual(motion.state, 'NORMAL')


class SeparationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / 'Проба с пробелами.mp3'
        self.src.write_bytes(b'fake recording')
        self.cancel = threading.Event()
        self.grids = []
        self.status = []
        self.time = np.arange(8 * rhythm.RATE) / rhythm.RATE
        self.channels = np.zeros((len(self.time), 6), dtype='f')
        guitar = np.sin(2*np.pi*220*self.time) * (self.time < 4)
        drums = np.sin(2*np.pi*74*self.time) * np.exp(-48*(self.time % .5))
        self.channels[:, 0] = .18 * guitar
        self.channels[:, 1] = .4 * drums
        self.channels[:, 3] = .35 * np.sin(2*np.pi*310*self.time)
        self.mix = rhythm.features(self.channels.sum(1))
        self.enterContext(patch.object(separation, 'CACHE', self.root))
        self.enterContext(patch.object(separation, 'available', return_value=True))
        self.decode = self.enterContext(patch.object(rhythm, '_decode_features', return_value=self.mix))
        self.worker = self.enterContext(patch.object(separation, 'separate', return_value=(self.channels, 'Demucs · CPU')))

    def analyze(self, enabled=True):
        rhythm.analyze('ffmpeg', self.src, self.cancel, self.grids.append,
                       demucs=enabled, report=self.status.append)

    def test_isolated_guitar_stops_while_vocals_continue(self):
        self.analyze()
        self.assertEqual([len(g[2]) for g in self.grids], [25, 31])
        classic, hybrid = self.grids
        rows = hybrid[2]
        self.assertEqual(rows[19, 0], 1)
        self.assertTrue(rows[14, 100])
        self.assertFalse(rows[14, 300])
        self.assertGreater(rows[28, 300], .1)
        self.assertEqual(rows[25, 300], 0)
        np.testing.assert_array_equal(rows[20:22], classic[2][20:22])
        self.assertGreater(np.count_nonzero(rows[18]), 8)
        self.assertTrue(np.all(np.isfinite(rows)))

    def test_mode_caches_are_independent_and_reusable_offline(self):
        self.analyze()
        self.decode.reset_mock()
        self.worker.reset_mock()
        self.grids.clear()
        with patch.object(separation, 'available', return_value=False):
            self.analyze(False)
            self.analyze()
        self.assertEqual([len(g[2]) for g in self.grids], [25, 31])
        self.decode.assert_not_called()
        self.worker.assert_not_called()
        self.assertIn('кэш', self.status[-1])

    def test_existing_guitar_wav_has_priority_and_invalidates_cache(self):
        self.analyze()
        self.src.with_suffix('.guitar.wav').write_bytes(b'new sidecar')
        self.decode.side_effect = [self.mix, np.zeros_like(self.mix)]
        self.analyze()
        self.assertFalse(self.grids[-1][2][14].any())
        self.assertIn('WAV', self.status[-1])
        self.assertEqual(self.worker.call_count, 2)

    def test_cancel_during_inference_keeps_only_classic(self):
        def stop(*args):
            self.cancel.set()
            return self.channels, 'Demucs · CPU'
        self.worker.side_effect = stop
        self.analyze()
        self.assertEqual(len(self.grids), 1)
        self.assertEqual(len(list((self.root / 'beats').glob('*.npz'))), 1)

    def test_failed_worker_falls_back_and_retries(self):
        self.worker.side_effect = RuntimeError('device error')
        with patch('sys.stderr'):
            self.analyze()
        self.assertIn('Classic', self.status[-1])
        self.assertEqual(len(self.grids), 1)
        self.worker.side_effect = None
        self.analyze()
        self.assertEqual(self.worker.call_count, 2)
        self.assertEqual(len(self.grids[-1][2]), 31)

    def test_missing_installation_and_classic_never_start_worker(self):
        with patch.object(separation, 'available', return_value=False):
            self.analyze()
            self.assertIn('Classic', self.status[-1])
        self.analyze(False)
        self.worker.assert_not_called()
        self.assertEqual([len(g[2]) for g in self.grids], [25, 25])

    def test_chunked_features_keep_the_original_time_axis(self):
        ref = rhythm.features(self.channels[:, 0])
        actual = rhythm._track_features(self.channels[:, 0], ref.shape[1], self.cancel)
        np.testing.assert_allclose(actual, ref, atol=1e-5)

    def test_drum_silence_preserves_original_pulse(self):
        classic = rhythm.beat_map(self.mix)
        quiet = rhythm.beat_map(self.mix, drums=np.zeros_like(self.mix))
        for a,b in zip(classic, quiet):
            np.testing.assert_array_equal(a, b)
