# -*- coding: utf-8 -*-
"""Tests for the Capy Nano TTS backend.

The default tests need no network. The others need the model: set CAPY_MODEL_DIR to a folder with
model.bin and text.bin.gz, or CAPY_RUN_INTEGRATION=1 to download it (1.9 MB).
"""
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pythaitts import TTS
from pythaitts.pretrained.capy import resolve_voice
from pythaitts.pretrained.capy.english import english_numbers
from pythaitts.pretrained.capy.normalize import normalize, prepare
from pythaitts.pretrained.capy.text import split_sentences


class TestCapyText(unittest.TestCase):
    def test_numbers_and_units(self):
        self.assertEqual(normalize("1,250 บาท"), "หนึ่งพันสองร้อยห้าสิบ บาท")
        self.assertEqual(normalize("21"), "ยี่สิบเอ็ด")

    def test_time_is_not_a_price(self):
        self.assertEqual(prepare("เวลา 14.30 น."), "เวลา 14:30 น.")
        self.assertEqual(prepare("ราคา 14.30 บาท"), "ราคา 14.30 บาท")

    def test_codes_phones_and_postcodes_are_spelled(self):
        self.assertEqual(prepare("รหัส OTP ของคุณคือ 4829"), "รหัส OTP ของคุณคือ 4 8 2 9")
        self.assertEqual(prepare("โทร 081 234 5678"), "โทร 081-234-5678")
        self.assertEqual(prepare("กรุงเทพฯ 10110"), "กรุงเทพฯ 1 0 1 1 0")

    def test_maiyamok_repeats_the_last_word(self):
        for text, spoken in (
            ("ขนมมากๆ", "ขนมมากมาก"),
            ("หอมมาก ๆ", "หอมมากมาก "),
            ("ตบแรงๆ", "ตบแรงแรง"),
            ("ฝนตกหนักๆ", "ฝนตกหนักหนัก"),
            ("ลมแรงๆ", "ลมแรงแรง"),
            ("ร้อนมากๆๆ", "ร้อนมากมากมาก"),
            ("เด็กๆ", "เด็กเด็ก"),
            ("สบายๆ", "สบายสบาย"),
            ("แข็งแรงๆ", "แข็งแรงแข็งแรง"),
            ("นักเรียนๆ", "นักเรียนนักเรียน"),
        ):
            self.assertEqual(normalize(text), spoken)

    def test_english_numbers(self):
        self.assertEqual(english_numbers("$25 in 2026"), "twenty five dollars in twenty twenty six")

    def test_sentences(self):
        self.assertEqual(split_sentences("สวัสดี. ไปไหน? ดี!"), ["สวัสดี.", "ไปไหน?", "ดี!"])
        self.assertEqual(len(split_sentences("เวลา 9.00 น. ถึง 10.00 น.")), 1)
        self.assertTrue(all(len(s) <= 220 for s in split_sentences("กขค " * 300)))


class TestCapyDispatch(unittest.TestCase):
    def test_voices(self):
        for name in (None, "thai_som", "female", "clean_female", "Linda"):
            self.assertEqual(resolve_voice(name), "female")
        self.assertEqual(resolve_voice("male"), "male")
        with self.assertRaises(ValueError):
            resolve_voice("nobody")

    @patch("pythaitts.pretrained.capy.CapyTTS")
    def test_tts_keeps_numbers_and_applies_custom_dict(self, capy_cls):
        tts = TTS(pretrained="capy", custom_dict={"เพชรบุรี": "เพ็ดชะบุรี"})
        capy_cls.assert_called_once_with()
        tts.tts("ไปเพชรบุรี 12 วัน", speaker_idx="male", filename="out.wav")
        tts.model.assert_called_once_with(
            text="ไปเพ็ดชะบุรี 12 วัน", speaker_idx="male", return_type="file", filename="out.wav"
        )


@unittest.skipUnless(
    os.environ.get("CAPY_MODEL_DIR") or os.environ.get("CAPY_RUN_INTEGRATION"),
    "set CAPY_MODEL_DIR or CAPY_RUN_INTEGRATION=1 to test with the model",
)
class TestCapyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tts = TTS(pretrained="capy", model_dir=os.environ.get("CAPY_MODEL_DIR"))

    def phonemes(self, text):
        return self.tts.model.text.encode(text)[2]

    def test_phonemes(self):
        self.assertEqual(self.phonemes("สวัสดีค่ะ"), "sa↓.wat↓.diː→ kʰaʔ↘")
        self.assertEqual(self.phonemes("What's"), "wˌʌts")

    def test_audio(self):
        for voice in ("female", "male"):
            x = self.tts.tts("สวัสดี Bangkok", speaker_idx=voice, return_type="waveform")
            self.assertEqual(x.dtype, np.float32)
            self.assertLessEqual(np.abs(x).max(), 1)
            self.assertGreater(np.sqrt((x * x).mean()), 0.02)
            fast = self.tts.tts("สวัสดี Bangkok", speaker_idx=voice, return_type="waveform", speed=1.5)
            self.assertLess(len(fast), 0.85 * len(x))

    def test_file(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as folder:
            path = self.tts.tts("ทดสอบ", filename=os.path.join(folder, "a.wav"))
            self.assertEqual(sf.info(path).samplerate, 24000)

    def test_stream(self):
        parts = list(self.tts.tts_stream("สวัสดีค่ะ วันนี้ 12 มกราคม", return_type="waveform"))
        self.assertTrue(parts and all(len(p) for p in parts))

    def test_nothing_to_read(self):
        with self.assertRaises(ValueError):
            self.tts.tts("🙂", return_type="waveform")


if __name__ == "__main__":
    unittest.main()
