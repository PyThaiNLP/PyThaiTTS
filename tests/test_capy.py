# -*- coding: utf-8 -*-
"""Unit tests for the Capy Nano TTS backend.

The default tests do not use the network. Set CAPY_RUN_INTEGRATION=1 to run the
real Hugging Face download + ONNX synthesis test (about 1 MB on first run).
"""
import os
import unittest
from unittest.mock import patch

import numpy as np

from pythaitts import TTS
from pythaitts.pretrained.capy import (
    normalize_for_speech,
    phonemes_to_ids,
    resolve_voice,
)


class TestCapyNormalization(unittest.TestCase):
    def test_phone_spaces(self):
        self.assertEqual(
            normalize_for_speech("โทร 02 123 4567"),
            "โทร 02-123-4567",
        )

    def test_mobile_spaces(self):
        self.assertEqual(
            normalize_for_speech("โทร 081 234 5678"),
            "โทร 081-234-5678",
        )

    def test_time_dot(self):
        self.assertEqual(
            normalize_for_speech("นัดประชุมเวลา 14.30 น."),
            "นัดประชุมเวลา 14:30 น.",
        )

    def test_price_decimal_is_preserved(self):
        self.assertEqual(
            normalize_for_speech("ราคา 14.30 บาท"),
            "ราคา 14.30 บาท",
        )

    def test_postcode_context(self):
        self.assertEqual(
            normalize_for_speech("กรุงเทพฯ 10110"),
            "กรุงเทพฯ 1 0 1 1 0",
        )


class TestCapyVoicesAndPhonemes(unittest.TestCase):
    def test_website_default_voice_is_male(self):
        self.assertEqual(resolve_voice(None), "clean_male")
        self.assertEqual(resolve_voice("thai_som"), "clean_male")
        self.assertEqual(resolve_voice("male"), "clean_male")

    def test_female_and_legacy_aliases(self):
        self.assertEqual(resolve_voice("clean_female"), "clean_female")
        self.assertEqual(resolve_voice("newvoice_female"), "clean_female")
        self.assertEqual(resolve_voice("Linda"), "clean_female")

    def test_unknown_voice_raises(self):
        with self.assertRaises(ValueError):
            resolve_voice("not-a-capy-voice")

    def test_phonemes_are_wrapped_with_bos_eos(self):
        self.assertEqual(
            phonemes_to_ids("ka", {"k": 1, "a": 2}),
            [0, 1, 2, 0],
        )

    def test_unknown_phoneme_raises(self):
        with self.assertRaises(ValueError):
            phonemes_to_ids("ka", {"k": 1})


class TestCapyTTSWrapper(unittest.TestCase):
    @patch("pythaitts.pretrained.capy.CapyTTS")
    def test_tts_dispatch_uses_capy_backend(self, capy_cls):
        tts = TTS(pretrained="capy", custom_dict={"เพชรบุรี": "เพ็ด-ชะ-บุ-รี"})
        self.assertIs(tts.model, capy_cls.return_value)
        capy_cls.assert_called_once()

        tts.tts("ทดสอบ", speaker_idx="clean_female", filename="out.wav")
        call = tts.model.call_args
        self.assertEqual(call.kwargs["speaker_idx"], "clean_female")
        self.assertEqual(call.kwargs["return_type"], "file")
        self.assertEqual(call.kwargs["filename"], "out.wav")
        self.assertEqual(call.kwargs["custom_dict"], {"เพชรบุรี": "เพ็ด-ชะ-บุ-รี"})


@unittest.skipUnless(
    os.environ.get("CAPY_RUN_INTEGRATION"),
    "set CAPY_RUN_INTEGRATION=1 to test the Hugging Face download",
)
class TestCapyIntegration(unittest.TestCase):
    def test_cached_hugging_face_model_synthesizes(self):
        tts = TTS(pretrained="capy")
        wave = tts.tts(
            "สวัสดีครับ",
            speaker_idx="clean_male",
            return_type="waveform",
        )
        self.assertEqual(wave.dtype, np.float32)
        self.assertGreater(len(wave), 0)
        self.assertEqual(tts.model.sample_rate, 24000)

    def test_default_voice_is_male_from_empty_speaker(self):
        tts = TTS(pretrained="capy")
        wave = tts.tts("สวัสดีครับ", return_type="waveform")
        self.assertEqual(wave.dtype, np.float32)
        self.assertGreater(len(wave), 0)


if __name__ == "__main__":
    unittest.main()
