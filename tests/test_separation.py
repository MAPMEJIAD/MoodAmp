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

    def neural(self):
        rhythm.analyze('ffmpeg', self.src, self.cancel, self.grids.append,
                       demucs=True, neural_kit=True, report=self.status.append)

    def test_neural_cache_preserves_original_motion_and_stem_meters(self):
        self.analyze()
        hybrid = self.grids[-1]
        kit = np.zeros((9,hybrid[2].shape[1]),'f')
        kit[[2,8],80] = .83
        with patch.object(rhythm.drum_transcription, 'available', return_value=True), \
             patch.object(rhythm.drum_transcription, 'transcribe', return_value=kit) as model:
            self.neural()
            model.assert_called_once()
            self.assertEqual(self.worker.call_args.args[-1], model.call_args.args[0])
            self.assertFalse(model.call_args.args[0].parent.exists())
        ready = self.grids[-1]
        self.assertEqual(len(ready[2]), rhythm.CYMBALS.stop)
        np.testing.assert_array_equal(ready[0], hybrid[0])
        np.testing.assert_array_equal(ready[2][:25], hybrid[2][:25])
        np.testing.assert_array_equal(ready[2][rhythm.MIX_ROWS:rhythm.STEM_ROWS],
                                      hybrid[2][rhythm.MIX_ROWS:rhythm.STEM_ROWS])
        np.testing.assert_array_equal(ready[2][rhythm.CYMBALS],kit[5:])
        self.worker.reset_mock()
        with patch.object(separation, 'available', return_value=False):
            self.neural()
            np.testing.assert_array_equal(self.grids[-1][2], ready[2])
            self.analyze()
            np.testing.assert_array_equal(self.grids[-1][2], hybrid[2])
        self.worker.assert_not_called()

    def test_missing_and_failed_kit_keep_hybrid_retryable(self):
        with patch.object(rhythm.drum_transcription, 'available', return_value=False):
            self.neural()
            self.assertIsNone(self.worker.call_args.args[-1])
            self.assertEqual(len(self.grids[-1][2]), rhythm.STEM_ROWS)
        with patch.object(rhythm.drum_transcription, 'available', return_value=True), \
             patch.object(rhythm.drum_transcription, 'transcribe', side_effect=ValueError('bad model')) as model, \
             patch('sys.stderr'):
            self.neural()
            self.assertIn('ошибка', self.status[-1])
            self.neural()
            self.assertEqual(model.call_count,2)
            self.assertEqual(len(self.grids[-1][2]), rhythm.STEM_ROWS)

    def test_cancel_during_kit_prediction(self):
        def stop(*args):
            self.cancel.set()
        with patch.object(rhythm.drum_transcription, 'available', return_value=True), \
             patch.object(rhythm.drum_transcription, 'transcribe', side_effect=stop):
            self.neural()
        self.assertEqual(len(self.grids),1)
        self.assertFalse(list((self.root/'beats').glob('*adtof*')))

    def test_pitch_drives_the_fret_even_with_a_louder_fixed_backing(self):
        # Use the same mix twice. Only the isolated guitar changes register.
        low = .07*np.tanh(3*np.sin(2*np.pi*73*self.time))
        high = .07*np.tanh(3*np.sin(2*np.pi*330*self.time))
        self.channels[:,0] = np.where(self.time<3,low,np.where(self.time<6,high,0.))
        grid = rhythm._separated_map(self.mix,self.channels,self.cancel)
        from metal_girl.stage import fret_path
        curve = fret_path(grid[2])
        self.assertLess(curve[100],2.5)
        self.assertGreater(curve[220],9.)
        self.assertTrue(np.all(np.diff(curve[140:190])>=-1e-5))
        self.assertLess(np.abs(np.diff(curve)).max(),1.36)
        np.testing.assert_allclose(curve[345:],curve[345])
        # User-supplied guitar audio takes precedence over the Demucs stem.
        sidecar = rhythm.features(low.astype('f'))
        manual = rhythm._separated_map(self.mix,self.channels,self.cancel,sidecar)
        self.assertLess(fret_path(manual[2])[220],2.5)

    def test_short_pitch_spikes_and_unpitched_frames_hold_the_grip(self):
        notes = np.full(500,110.)
        notes[100:105] = 440.
        notes[140:170] = 0.
        notes[200:400] = 330.
        present = np.ones(500)
        present[200:400] = 0.
        path = rhythm.fret_positions(notes,present)
        np.testing.assert_allclose(path,4.,atol=.01)

    def test_isolated_guitar_stops_while_vocals_continue(self):
        self.analyze()
        self.assertEqual([len(g[2]) for g in self.grids], [rhythm.MIX_ROWS, rhythm.MIX_ROWS + 6])
        classic, hybrid = self.grids
        rows = hybrid[2]
        self.assertEqual(rows[19, 0], 1)
        self.assertTrue(rows[14, 100])
        self.assertFalse(rows[14, 300])
        self.assertGreater(rows[rhythm.MIX_ROWS + 3, 300], .1)
        self.assertEqual(rows[rhythm.MIX_ROWS, 300], 0)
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
        self.assertEqual([len(g[2]) for g in self.grids], [rhythm.MIX_ROWS, rhythm.MIX_ROWS + 6])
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
        self.assertEqual(len(self.grids[-1][2]), rhythm.MIX_ROWS + 6)

    def test_missing_installation_and_classic_never_start_worker(self):
        with patch.object(separation, 'available', return_value=False):
            self.analyze()
            self.assertIn('Classic', self.status[-1])
        self.analyze(False)
        self.worker.assert_not_called()
        self.assertEqual([len(g[2]) for g in self.grids], [rhythm.MIX_ROWS]*2)

    def test_chunked_features_keep_the_original_time_axis(self):
        ref = rhythm.features(self.channels[:, 0])
        actual = rhythm._track_features(self.channels[:, 0], ref.shape[1], self.cancel)
        np.testing.assert_allclose(actual, ref, atol=1e-5)

    def test_drum_silence_preserves_original_pulse(self):
        classic = rhythm.beat_map(self.mix)
        quiet = rhythm.beat_map(self.mix, drums=np.zeros_like(self.mix))
        for a,b in zip(classic, quiet):
            np.testing.assert_array_equal(a, b)
