"""Exercise the player controls without opening a device or a GL window."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QDialog

from metal_girl.app import SonyStyle
from metal_girl.chooser import CharacterCard, CharacterChooser


class CharacterChoiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        settings = QSettings(str(Path(folder.name) / "player.ini"), QSettings.IniFormat)
        with patch("metal_girl.app.QSettings", return_value=settings):
            self.player = SonyStyle("doomer")
        self.addCleanup(self.player.deleteLater)
        self.addCleanup(self.player.close)

    def test_band_mode_keeps_the_loaded_track(self):
        w = self.player
        token = w.engine.analysis_cancel
        self.assertTrue(w.charlie.independent)
        for enabled in (False,True):
            w.independent.click()
            self.assertEqual(w.charlie.independent,enabled)
            self.assertEqual(w.settings.value("independent_band",type=bool),enabled)
            self.assertIs(w.engine.analysis_cancel,token)

    def test_analysis_selector_persists_both_modes(self):
        w = self.player
        for index in (0, 2, 1, 0):
            w.analyzer.setCurrentIndex(index)
            self.assertEqual(w.engine.demucs, index>0)
            self.assertEqual(w.engine.neural_kit, index==2)
            if index:
                self.assertEqual(w.settings.value("neuralDrums", type=bool), index==2)

    def test_select_and_cancel(self):
        dialog = CharacterChooser(self.player, "doomer")
        cards = {card.key: card for card in dialog.findChildren(CharacterCard)}
        self.assertTrue(cards["doomer"].current)
        cards["charlie"].click()
        self.assertEqual(dialog.result(), QDialog.Accepted)
        self.assertEqual(dialog.selection, "charlie")
        with patch.object(CharacterChooser, "exec", return_value=QDialog.Rejected):
            self.player.amp.character.click()
        self.assertEqual(self.player.character, "doomer")

    def test_switch_keeps_audio_and_amplifier(self):
        w = self.player
        engine = w.engine
        engine.playing = True
        engine.position = 23.5
        engine.state_changed.emit("PLAY")
        w.playlist = ["One.wav", "Two.wav"]
        w.current_index = 1
        w.amp.title = "Two"
        w.preset.setCurrentText("ROCK")
        w.volume_slider.setValue(42)
        w.mute_btn.click()
        token = engine.analysis_cancel
        w.switch_character("charlie")
        self.assertIs(w.engine, engine)
        self.assertIs(engine.analysis_cancel, token)
        self.assertEqual(engine.position, 23.5)
        self.assertTrue(engine.playing)
        self.assertEqual(w.current_index, 1)
        self.assertEqual(w.amp.title, "Two")
        self.assertEqual(w.amp.state, "PLAY")
        self.assertEqual(w.volume_slider.value(), 0)
        self.assertEqual(w.preset.currentText(), "ROCK")
        self.assertEqual(w.eq_sliders[1].value(), 4)
        self.assertFalse(w.doomer.timer.isActive())
        self.assertTrue(w.charlie.timer.isActive())
        self.assertFalse(w.doomer.panel_capture.isEnabled())
        w.switch_character("doomer")
        self.assertTrue(w.doomer.panel_capture.isEnabled())
        self.assertTrue(w.camera.isHidden())
        self.assertFalse(w.charlie.timer.isActive())
        w.mute_btn.click()
        self.assertEqual(w.volume_slider.value(), 42)

    def test_pause_keeps_each_pose_until_seek(self):
        w = self.player
        w.engine.playing = True
        w.engine.position = 6.
        w.engine.pause()
        with patch.object(w.charlie, "on_seek") as charlie, patch.object(w.doomer, "on_seek") as doomer:
            w.switch_character("charlie")
            charlie.assert_called_once_with(6.)
            w.switch_character("doomer")
            doomer.assert_not_called()
            w.engine.position = 35.
            w.engine.seeked.emit(35.)
            doomer.assert_called_once_with(35.)
            w.switch_character("charlie")
            charlie.assert_called_with(35.)
            self.assertTrue(w.engine.paused)
            self.assertTrue(w.charlie.paused)
