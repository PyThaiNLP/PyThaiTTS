# -*- coding: utf-8 -*-
"""Xajja TTS. Needs wasmtime and, on first use, the network (0.84 MB from Hugging Face)."""
import os
import tempfile
import unittest
import wave

import numpy as np

try:
    import wasmtime  # noqa: F401
except ImportError:
    wasmtime = None

from pythaitts import TTS


@unittest.skipIf(wasmtime is None, "wasmtime is not installed")
class TestXajja(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tts = TTS(pretrained="xajja")

    def test_waveform(self):
        x = self.tts.tts("สวัสดีครับ วันนี้อากาศดีมาก", return_type="waveform")
        self.assertEqual(x.dtype, np.float32)
        self.assertGreater(len(x), 24000)
        self.assertLessEqual(float(np.abs(x).max()), 1.0)

    def test_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.tts.tts("ราคา 1,250 บาท", filename=os.path.join(d, "a.wav"))
            with wave.open(f) as w:
                self.assertEqual((w.getframerate(), w.getnchannels(), w.getsampwidth()), (24000, 1, 2))
                self.assertGreater(w.getnframes(), 24000)

    def test_numbers_and_repeat_mark_are_read_by_the_model(self):
        pieces, refused, skipped = self.tts.model.read("ค่อยๆ เดิน 25 นาที")
        self.assertEqual((refused, skipped), ([], []))
        written = self.tts.model.read("ค่อยค่อย เดิน ยี่สิบห้า นาที")[0]
        sounds = lambda ps: [(a, t) for ph, tones, _ in ps for a, t in zip(ph, tones) if t]  # without the pauses
        self.assertEqual(sounds(pieces), sounds(written))

    def test_unreadable_parts_are_left_out(self):
        pieces, refused, _ = self.tts.model.read("ดูที่ www.example.com นะครับ")
        self.assertTrue(pieces)
        self.assertEqual([why for _, why in refused], ["url_or_email"])

    def test_nothing_to_say(self):
        self.assertEqual(len(self.tts.tts("...", return_type="waveform")), 0)

    def test_speed_and_long_text(self):
        slow, fast = (self.tts.tts("ทดสอบความเร็ว", return_type="waveform", speed=s) for s in (0.8, 1.6))
        self.assertGreater(len(slow), 1.5 * len(fast))
        self.assertGreater(len(self.tts.model.read("การเดินทางครั้งนี้ใช้เวลานานมาก " * 12)[0]), 2)

    def test_stream(self):
        self.assertGreater(len(list(self.tts.stream("สวัสดีครับ วันนี้อากาศดีมาก"))), 0)


if __name__ == "__main__":
    unittest.main()
