# -*- coding: utf-8 -*-
"""Capy Nano TTS v0.2.5 — small CPU Thai TTS with two voices.

Model, demo, metrics and limits:
https://huggingface.co/redeian/capy-nano-tts

The model is a stateful streaming ONNX graph with two voices (`clean_male` is the
default; `clean_female` is also available), 24 kHz and a 36-phoneme first chunk.
Weights and the tiny voice/vector files are downloaded from Hugging Face on first
use. No model files are bundled in this package.

The model weights are Apache-2.0. Its E13 lineage uses MaFaiTTS-v1-dataset
(CC-BY-SA-4.0); see the model card and NOTICE for attribution obligations.
"""
from __future__ import annotations

import json
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Union

import numpy as np

_REPO = "redeian/capy-nano-tts"
_REVISION = "89e0604e034ae720cb13bf4d895d20ff26f240a6"  # v0.2.5 model release
_MODEL_FILE = "capy_nano_tts_stream_int8_min_perrow.onnx"
_VOCAB_FILE = "vocab.json"
_VOICE_FILES = {
    "clean_female": "voices/clean_female.bin",
    "clean_male": "voices/clean_male.bin",
}
_STATE_NAMES = (
    "enc_kv",
    "dec_kv",
    "enc_pos",
    "dec_pos",
    "stem_buf",
    "conv_buf",
    "phase_state",
    "ola_tail",
    "noise_pos",
)
_CHUNK_INIT = 36
_CHUNK_STEP = 8
_LOOKAHEAD = 8
_DEFAULT_VOICE = "clean_male"

_VOICE_ALIASES = {
    "clean_male": "clean_male",
    "male": "clean_male",
    "m": "clean_male",
    "newvoice_male": "clean_male",
    "clean_female": "clean_female",
    "female": "clean_female",
    "f": "clean_female",
    "newvoice_female": "clean_female",
    "linda": "clean_female",
    "th_f_1": "clean_female",
}


def normalize_for_speech(text: str) -> str:
    """Apply the frontend normalization used by the Capy Nano browser demo."""
    s = unicodedata.normalize("NFC", text)
    s = re.sub(r"[\u200B-\u200D\uFEFF]", "", s)

    # Phone numbers written with spaces are common in Thai input. Convert the
    # digit groups to the hyphenated form in an explicit phone context only.
    s = re.sub(
        r"((?:โทร(?:ศัพท์)?|เบอร์|ติดต่อ|call|tel)\s*[:.]?\s*)"
        r"(0\d{1,2})[\s-]?(\d{3})[\s-]?(\d{4})(?!\d)",
        lambda m: m.group(1) + m.group(2) + "-" + m.group(3) + "-" + m.group(4),
        s,
        flags=re.IGNORECASE,
    )

    # Thai postcodes are spoken digit-by-digit in address contexts.
    if re.search(
        r"(รหัสไปรษณีย์|ที่อยู่|ส่งของมาที่|จัดส่ง|จังหวัด|อำเภอ|เขต|แขวง|ตำบล|"
        r"กรุงเทพ|นคร|เชียง|ภูเก็ต|ขอนแก่น|ชลบุรี|ระยอง|สงขลา)",
        s,
    ):
        s = re.sub(r"(?<!\d)(\d{5})(?!\d)", lambda m: " ".join(m.group(1)), s)

    # Spoken Thai time is commonly written as 14.30 น. Keep prices/decimals
    # unchanged (14.30 บาท must remain a decimal).
    s = re.sub(
        r"\b([01]?\d|2[0-3])\.([0-5]\d)(?=\s*(?:น\.|นาฬิกา))",
        lambda m: m.group(1) + ":" + m.group(2),
        s,
    )
    return re.sub(r"\s+", " ", s).strip()


def resolve_voice(speaker_idx: Optional[str], default_voice: str = _DEFAULT_VOICE) -> str:
    """Resolve PyThaiTTS speaker names/aliases to a shipped Capy voice."""
    default = _VOICE_ALIASES.get(str(default_voice).strip().lower())
    if default is None:
        raise ValueError(
            "Capy Nano TTS supports default_voice 'clean_male' or 'clean_female'."
        )
    if speaker_idx is None or str(speaker_idx).strip().lower() in ("", "thai_som"):
        return default
    name = _VOICE_ALIASES.get(str(speaker_idx).strip().lower())
    if name is None:
        raise ValueError(
            "Capy Nano TTS voices are 'clean_male' (default) and 'clean_female'; "
            "got %r." % (speaker_idx,)
        )
    return name


def phonemes_to_ids(phonemes: str, vocab: Dict[str, int]) -> list:
    """Add BOS/EOS and map a Kokoro phoneme string through Capy's vocab."""
    missing = sorted({ch for ch in phonemes if ch not in vocab})
    if missing:
        raise ValueError(
            "Capy Nano TTS vocab is missing phoneme(s): %s" % " ".join(missing)
        )
    return [0] + [int(vocab[ch]) for ch in phonemes] + [0]


def _local_paths(model_dir: Union[str, Path]) -> Dict[str, Path]:
    """Resolve a local HF snapshot/package root or its `model/` directory."""
    base = Path(model_dir)
    if (base / "model" / _MODEL_FILE).is_file():
        base = base / "model"
    paths = {
        "model": base / _MODEL_FILE,
        "vocab": base / _VOCAB_FILE,
    }
    for name, rel in _VOICE_FILES.items():
        paths[name] = base / rel
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError("Capy Nano TTS: missing %s (%s)" % (key, path))
    return paths


def _download_paths() -> Dict[str, Path]:
    from huggingface_hub import hf_hub_download

    paths = {"model": _MODEL_FILE, "vocab": _VOCAB_FILE}
    for name, rel in _VOICE_FILES.items():
        paths[name] = rel
    return {
        key: Path(
            hf_hub_download(
                repo_id=_REPO,
                filename="model/" + rel,
                revision=_REVISION,
            )
        )
        for key, rel in paths.items()
    }


class CapyTTS:
    """Capy Nano TTS v0.2.5 (ONNX Runtime, CPU, 24 kHz, two voices)."""

    sample_rate = 24000

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        default_voice: str = _DEFAULT_VOICE,
        intra_op_threads: int = 2,
        custom_dict: Optional[Union[dict, str, Path, Iterable]] = None,
        **kwargs,
    ) -> None:
        """
        :param str model_dir: local HF snapshot/package root or its `model/` folder;
            if omitted, the pinned v0.2.5 files are downloaded from Hugging Face.
        :param str default_voice: `clean_male` (website default) or `clean_female`.
        :param int intra_op_threads: ONNX Runtime intra-op CPU threads.
        :param custom_dict: Optional FastThaiG2P pronunciation dictionary.
        """
        self.default_voice = resolve_voice(default_voice)
        self._paths = _local_paths(model_dir) if model_dir else _download_paths()

        import onnxruntime as ort

        options = ort.SessionOptions()
        if intra_op_threads:
            options.intra_op_num_threads = int(intra_op_threads)
            options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self._paths["model"]),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._inputs = {i.name: i for i in self._session.get_inputs()}
        self._output_names = [o.name for o in self._session.get_outputs()]

        self._voices = {}
        for name, _ in _VOICE_FILES.items():
            voice = np.fromfile(self._paths[name], dtype=np.float32)
            if voice.size != 224:
                raise ValueError(
                    "Capy Nano TTS: voice %s must contain 224 float32 values, got %d"
                    % (name, voice.size)
                )
            self._voices[name] = voice.reshape(1, 224).copy()

        self._vocab = json.loads(
            self._paths["vocab"].read_text(encoding="utf-8")
        )
        from pythaitts.pretrained.fastthaig2p import G2P, ipa_to_kokoro

        self._g2p = G2P(custom_dict=custom_dict)
        self._ipa_to_kokoro = ipa_to_kokoro

    def add_custom_dict(self, custom_dict) -> None:
        """Add custom word pronunciations to the G2P engine."""
        self._g2p.add_custom_dict(custom_dict)

    def set_custom_dict(self, custom_dict) -> None:
        """Replace the G2P custom dictionary."""
        self._g2p.set_custom_dict(custom_dict)

    def text_to_phonemes(self, text: str, custom_dict=None) -> str:
        """Thai/English text -> Kokoro phoneme string for this model."""
        normalized = normalize_for_speech(text)
        ipa = self._g2p.convert(normalized, custom_dict=custom_dict)
        return self._ipa_to_kokoro(ipa)

    def _text_to_ids(self, text: str, custom_dict=None) -> list:
        phonemes = self.text_to_phonemes(text, custom_dict=custom_dict)
        if not phonemes:
            raise ValueError("Capy Nano TTS: text produced no phonemes")
        return phonemes_to_ids(phonemes, self._vocab)

    def _voice_vector(self, speaker_idx: Optional[str]) -> np.ndarray:
        return self._voices[resolve_voice(speaker_idx, self.default_voice)]

    def _initial_states(self) -> Dict[str, np.ndarray]:
        states = {}
        for name in _STATE_NAMES:
            info = self._inputs[name]
            shape = [d if isinstance(d, int) else 1 for d in info.shape]
            dtype = np.int64 if "int64" in info.type else np.float32
            states[name] = np.zeros(shape, dtype=dtype)
        return states

    def _iter_audio(self, ids: list, voice: np.ndarray) -> Iterator[np.ndarray]:
        states = self._initial_states()
        pos, chunk = 0, _CHUNK_INIT
        while pos < len(ids):
            commit = min(chunk, len(ids) - pos)
            window = ids[pos : pos + commit + _LOOKAHEAD]
            out = self._session.run(
                None,
                {
                    "phoneme_chunk": np.array([window], dtype=np.int64),
                    "voice_vec": voice,
                    "commit_len": np.array([commit], dtype=np.int64),
                    **states,
                },
            )
            om = dict(zip(self._output_names, out))
            audio = np.asarray(om["audio_chunk"], dtype=np.float32).reshape(-1)
            if audio.size:
                yield audio
            for name in _STATE_NAMES:
                next_state = om.get("new_" + name)
                if next_state is not None:
                    states[name] = next_state
            pos += commit
            chunk += _CHUNK_STEP

    def stream_audio(
        self,
        text: str,
        speaker_idx: Optional[str] = None,
        custom_dict=None,
    ) -> Iterator[np.ndarray]:
        """Yield float32 24 kHz audio blocks from the stateful streaming graph."""
        ids = self._text_to_ids(text, custom_dict=custom_dict)
        yield from self._iter_audio(ids, self._voice_vector(speaker_idx))

    def generate(
        self,
        text: str,
        speaker_idx: Optional[str] = None,
        custom_dict=None,
    ) -> np.ndarray:
        """Thai/English text -> float32 mono audio, 24 kHz."""
        pieces = list(self.stream_audio(text, speaker_idx=speaker_idx, custom_dict=custom_dict))
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)

    def synthesize(
        self,
        text: str,
        filename: Union[str, Path],
        speaker_idx: Optional[str] = None,
        custom_dict=None,
    ) -> Path:
        """Thai/English text -> 16-bit WAV file, 24 kHz."""
        import soundfile as sf

        audio = self.generate(text, speaker_idx=speaker_idx, custom_dict=custom_dict)
        out = Path(filename)
        sf.write(str(out), audio, self.sample_rate, subtype="PCM_16")
        return out

    def __call__(
        self,
        text: str,
        speaker_idx: Optional[str] = None,
        return_type: str = "file",
        filename: Optional[str] = None,
        custom_dict=None,
        **kwargs,
    ):
        """
        :param str speaker_idx: `clean_male` (default), `clean_female`, or a
            compatibility alias such as `newvoice_female` / `Linda`.
        :param str return_type: `file` or `waveform`.
        """
        if return_type in ("waveform", "wave", "numpy"):
            return self.generate(
                text, speaker_idx=speaker_idx, custom_dict=custom_dict
            )
        if return_type != "file":
            raise ValueError(
                "Capy Nano TTS supports return_type 'file' or 'waveform'; got %r"
                % (return_type,)
            )
        if filename is None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
                filename = fp.name
        return str(
            self.synthesize(
                text,
                filename,
                speaker_idx=speaker_idx,
                custom_dict=custom_dict,
            )
        )


__all__ = [
    "CapyTTS",
    "normalize_for_speech",
    "phonemes_to_ids",
    "resolve_voice",
]
