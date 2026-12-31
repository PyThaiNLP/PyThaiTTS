# -*- coding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
"""Capy Nano TTS v0.3: Thai and English text to speech with 647k parameters.

Model, demo, metrics and limits: https://huggingface.co/redeian/capy-nano-tts

Two voices (`female`, `male`), 24 kHz, CPU only, NumPy only. The two model files (1.9 MB together) are
downloaded from Hugging Face on first use. The text front end builds on MakHamTTS and FastThaiG2P
(PyThaiNLP), misaki (hexgrad) and misaki-js (Crealika), all Apache-2.0.
"""
import gzip
import tempfile
from pathlib import Path
from typing import Iterator, Optional, Union

import numpy as np

_REPO = "redeian/capy-nano-tts"
_REVISION = "2e7674e5015f5a33bc527f37c9607fda7bec5c03"  # v0.3
_FILES = ("capy/model.bin", "capy/text.bin.gz")
VOICES = ("female", "male")
_ALIASES = {"clean_female": "female", "newvoice_female": "female", "linda": "female", "clean_male": "male"}


def resolve_voice(speaker_idx: Optional[str], default: str = "female") -> str:
    """PyThaiTTS speaker name -> `female` or `male`."""
    name = str(speaker_idx or "").strip().lower()
    if name in ("", "thai_som"):  # PyThaiTTS default speaker
        return default
    name = _ALIASES.get(name, name)
    if name not in VOICES:
        raise ValueError("Capy Nano TTS voices are 'female' and 'male'; got %r" % (speaker_idx,))
    return name


def _model_files(model_dir):
    if model_dir is None:
        from huggingface_hub import hf_hub_download

        return [hf_hub_download(_REPO, name, revision=_REVISION) for name in _FILES]
    base = Path(model_dir)
    paths = [base / Path(name).name for name in _FILES]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError("Capy Nano TTS: missing %s" % path)
    return paths


class CapyTTS:
    """Capy Nano TTS v0.3 (NumPy, CPU, 24 kHz, two voices)."""

    sample_rate = 24000

    def __init__(self, model_dir: Optional[Union[str, Path]] = None, default_voice: str = "female") -> None:
        """
        :param str model_dir: folder with `model.bin` and `text.bin.gz`; downloaded if omitted.
        :param str default_voice: `female` or `male`.
        """
        from pythaitts.pretrained.capy.engine import Engine
        from pythaitts.pretrained.capy.text import TextFrontEnd

        self.default_voice = resolve_voice(default_voice)
        model, text = [Path(p).read_bytes() for p in _model_files(model_dir)]
        self.engine, self.text = Engine(model), TextFrontEnd(gzip.decompress(text))

    def stream_audio(self, text: str, speaker_idx: Optional[str] = None, speed: float = 1.0) -> Iterator[np.ndarray]:
        """Yield float32 audio, one sentence at a time."""
        from pythaitts.pretrained.capy.text import split_sentences

        if not speed > 0:
            raise ValueError("speed must be greater than 0")
        voice, lead = VOICES.index(resolve_voice(speaker_idx, self.default_voice)), 0.1
        for sentence in split_sentences(text):
            ids, pauses, _ = self.text.encode(sentence)
            if len(ids) < 3:
                continue
            x = self.engine.synthesize(ids, voice, pauses, speed)
            x = x[int(round((0.3 - lead) * self.sample_rate)) :] * 1.1
            size = np.abs(x)
            loud = np.sign(x) * (0.8 + 0.18 * np.tanh((size - 0.8) / 0.18))
            yield np.where(size <= 0.8, x, loud).astype(np.float32)
            lead = 0.25  # silence kept between sentences

    def generate(self, text: str, speaker_idx: Optional[str] = None, speed: float = 1.0) -> np.ndarray:
        """Thai/English text -> float32 mono audio, 24 kHz."""
        pieces = list(self.stream_audio(text, speaker_idx, speed))
        if not pieces:
            raise ValueError("Capy Nano TTS: nothing to read in the text")
        return np.concatenate(pieces)

    def __call__(
        self,
        text: str,
        speaker_idx: Optional[str] = None,
        return_type: str = "file",
        filename: Optional[str] = None,
        speed: float = 1.0,
    ):
        """
        :param str speaker_idx: `female` (default) or `male`.
        :param str return_type: `file` or `waveform`.
        :param float speed: 1.0 is normal; larger is faster.
        """
        if return_type not in ("file", "waveform"):
            raise ValueError("Capy Nano TTS supports return_type 'file' or 'waveform'; got %r" % (return_type,))
        audio = self.generate(text, speaker_idx, speed)
        if return_type == "waveform":
            return audio
        import soundfile as sf

        if filename is None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
                filename = fp.name
        sf.write(str(filename), audio, self.sample_rate, subtype="PCM_16")
        return str(filename)
