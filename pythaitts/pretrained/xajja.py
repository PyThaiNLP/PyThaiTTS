# -*- coding: utf-8 -*-
"""
Xajja TTS (สัจจะ TTS): one Thai male voice, 750,633 parameters, offline on the CPU.

Model, demo and limits: https://huggingface.co/Eggchad/xajja-tts
The text reader and the voice engine are the two small WebAssembly files of that repository; they run here through
`wasmtime` (pip install wasmtime). Nothing is bundled: voice and programs (Apache-2.0) and the word list
(CC BY-SA 4.0) are downloaded from Hugging Face on first use, about 0.84 MB.
"""
import gzip
import logging
import re
import struct
import tempfile
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import numpy as np

_REPO = "Eggchad/xajja-tts"
_REVISION = "fc65fda915e7987089903497ad1a0f6e5f00e69a"  # v0.1
_FILES = ("js/tinyfront.wasm.gz", "words/words.bin", "js/engine.wasm.gz", "voice.bin")

_MIN, _MAX = 20, 110  # symbols in one piece
_BOS, _EOS, _SP, _COMMA, _STOP, _SEMI, _PHR = 1, 2, 3, 4, 5, 8, 11
_L = "A-Za-zÀ-öø-ſ\u1ea0-\u1ef9\u212aก-ะาำเ-ๆ"  # letters and marks that get past _BAD
_M = "\u0300-\u036f\u0e31\u0e34-\u0e3a\u0e47-\u0e4e"
# characters the reader refuses wherever they stand
_BAD = re.compile(
    "[^\t-\r -\"$-;?-[\\]_-{}~\x85\xa0£¥«\xad°»À-öø-ſ\u0300-\u036fก-\u0e39฿-\u0e4d\u1ea0-\u1ef9"
    "\u2000-\u200d–—‘’“”„…\u2028\u2029\u202f\u205f\u2060€\u212a\u3000\ufe0f\ufeff\\d]"
)
# and those it reads only beside a number or a Latin letter
_LOOSE = re.compile(
    "(?<!\\d)(?<!\\d )[/$%£¥°€฿](?! ?\\d|ชม|h\\b)|\u0e4d(?!า)|(?<![A-Za-zÀ-ſ\u0300-\u036f])[\u0300-\u036f]"
)
_LONG = re.compile(r"\d{51}")
# a space between two words, never beside a number, a dash or ๆ: a cut there cannot change a reading
_GAP = re.compile(f"(?<=[{_L}{_M}]) +(?=(?!ๆ)[{_L}])|(?<=[?!;]) +")
_LINES = re.compile("[\n\r\x85\u2028\u2029]+")
_EMPTY = ("nothing_to_say", "no_words")

Piece = Tuple[bytes, bytes, bytes]


class _Wasm:
    """A WebAssembly file without imports, and bytes in and out of its memory."""

    def __init__(self, path):
        try:
            import wasmtime
        except ImportError as e:
            raise ImportError("Xajja TTS needs wasmtime: pip install wasmtime") from e
        self.store = wasmtime.Store()
        module = wasmtime.Module(self.store.engine, gzip.decompress(Path(path).read_bytes()))
        self.exports = wasmtime.Instance(self.store, module, []).exports(self.store)
        self.memory = self.exports["memory"]

    def call(self, name, *args):
        return self.exports[name](self.store, *args)

    def put(self, data: bytes) -> int:
        p = self.call("mem", len(data)) & 0xFFFFFFFF
        self.memory.write(self.store, data, p)
        return p

    def take(self, p: int, n: int) -> bytes:
        p &= 0xFFFFFFFF
        return bytes(self.memory.read(self.store, p, p + n))


def _split(phonemes: bytes, tones: bytes, places: bytes) -> List[Piece]:
    """One reading -> pieces of at most _MAX symbols, cut after a sentence, else at a pause, else between words."""
    out, end, i = [], len(phonemes) - 1, 1
    while i < end:
        e = end
        for k in range(i + _MIN, min(end, i + _MAX)):
            if _STOP <= phonemes[k] < _SEMI:
                e = k + 1
                break
        if e - i > _MAX:
            n = -(-(end - i) // _MAX)
            want = i + (end - i) / n

            def near(ok):
                best = 0
                for k in range(i + _MIN, i + _MAX + 1):
                    if ok(k) and abs(k - want) < abs(best - want):
                        best = k
                return best

            e = (
                near(lambda k: phonemes[k] in (_PHR, _COMMA) or _SEMI <= phonemes[k] < _PHR)
                or near(lambda k: phonemes[k] == _SP)
                or near(lambda k: places[k] == 0)
                or i + _MAX
            )
        if any(tones[i:e]):
            out.append(
                (
                    bytes([_BOS]) + phonemes[i:e] + bytes([_EOS]),
                    b"\0" + tones[i:e] + b"\0",
                    b"\3" + places[i:e] + b"\3",
                )
            )
        i = e
        while i < end and places[i] == 3:  # the pause at the cut
            i += 1
    return out


class XajjaTTS:
    """Xajja TTS. Reads numbers, dates and ๆ by itself, so it takes the text as it was written."""

    sample_rate = 24000

    def __init__(self, model_dir: Optional[Union[str, Path]] = None, speed: float = 1.0, **kwargs) -> None:
        """
        :param str model_dir: folder with the files of the Hugging Face repository; downloaded if not given
        :param float speed: 0.25 to 4
        """
        if model_dir:
            files = [Path(model_dir) / f for f in _FILES]
        else:
            from huggingface_hub import hf_hub_download

            files = [hf_hub_download(repo_id=_REPO, filename=f, revision=_REVISION) for f in _FILES]
        self.speed = speed
        self._front, self._engine = _Wasm(files[0]), _Wasm(files[2])
        words, voice = Path(files[1]).read_bytes(), Path(files[3]).read_bytes()
        p = self._front.put(words)
        self._words = self._front.call("load", p, len(words))
        self._front.call("drop_mem", p, len(words))
        p = self._engine.put(voice)
        self._voice = self._engine.call("voice_open", p, len(voice))
        self._engine.call("drop_mem", p, len(voice))
        if not self._words or not self._voice:
            raise ValueError("Xajja TTS: words.bin or voice.bin is damaged")

    def _say(self, text: str):
        """-> (phoneme ids, tones, places), or the reason why the text cannot be read"""
        w, data = self._front, text.encode("utf-8")
        q = w.put(data)
        r = w.call("speak", self._words, q, len(data))
        head = struct.unpack("<I", w.take(r, 4))[0]
        bad = head >= 2**31
        n = head - 2**31 if bad else 3 * head
        u = w.take(r + 4, n)
        w.call("drop_mem", q, len(data))
        w.call("drop_mem", r, n + 4)
        return u.decode("utf-8") if bad else (u[0::3], u[1::3], u[2::3])

    def read(self, text: str) -> Tuple[List[Piece], List[Tuple[str, str]], List[str]]:
        """-> pieces for the voice, refused parts with the reason, skipped characters"""
        pieces, refused, skipped = [], [], {}

        def drop(t, what):
            def one(m):
                skipped[m.group()] = True
                return "" if re.match(f"[{_M}]", m.group()) else " "

            return what.sub(one, t)

        def tell(t):
            if _LONG.search(t):
                return "long_number"
            r = self._say(t)
            return self._say(drop(t, _LOOSE)) if r == "unreadable_character" else r

        def add(t):
            r = tell(t)
            if not isinstance(r, str):
                pieces.extend(_split(*r))
            elif r not in _EMPTY:
                refused.append((t.strip(), r))

        for line in _LINES.split(drop(text, _BAD)):
            r = tell(line)
            if not isinstance(r, str):
                pieces.extend(_split(*r))
                continue
            if r in _EMPTY:
                continue
            good = ""  # leave out only the words that are refused
            for part in _GAP.split(line):
                q = tell(part)
                if not isinstance(q, str):
                    good += part + " "
                    continue
                if good:
                    add(good)
                good = ""
                if q not in _EMPTY:
                    refused.append((part.strip(), q))
            if good:
                add(good)
        return pieces, refused, list(skipped)

    def stream_audio(self, text: str, speed: Optional[float] = None) -> Iterator[np.ndarray]:
        """Short blocks of float32 samples (24 kHz), the first one long before the text is finished."""
        speed = self.speed if speed is None else speed
        pieces, refused, skipped = self.read(text)
        for part, why in refused:
            logging.warning("Xajja TTS cannot read %r (%s)", part, why)
        if skipped:
            logging.warning("Xajja TTS skipped: %s", " ".join(skipped))
        w = self._engine
        for ph, tones, places in pieces:
            ids = bytes(x for t in zip(ph, tones, places) for x in t)
            p = w.put(ids)
            ok = w.call("start", self._voice, p, len(ph), speed)
            w.call("drop_mem", p, len(ids))
            if not ok:
                raise ValueError("Xajja TTS: speed must be from 0.25 to 4")
            while True:
                n = w.call("next", self._voice)
                if not n:
                    break
                yield np.frombuffer(w.take(w.call("samples", self._voice), 4 * n), dtype="<f4").copy()

    def generate(self, text: str, speed: Optional[float] = None) -> np.ndarray:
        """Thai text -> float32 samples, 24 kHz, one channel"""
        blocks = list(self.stream_audio(text, speed))
        return np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)

    def synthesize(self, text: str, output_path: Union[str, Path], speed: Optional[float] = None) -> Path:
        """Thai text -> 16-bit WAV with a note inside that a computer made the voice"""
        x = np.clip(self.generate(text, speed).astype(np.float64), -1.0, 1.0)
        pcm = np.floor(x * 32767 + 0.5).astype("<i2").tobytes()
        note = b"Synthetic speech, made by a computer\0\0"
        info = b"LIST" + struct.pack("<I", 12 + len(note)) + b"INFOICMT" + struct.pack("<I", len(note)) + note
        fmt = b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, self.sample_rate, 2 * self.sample_rate, 2, 16)
        body = fmt + b"data" + struct.pack("<I", len(pcm)) + pcm + info
        Path(output_path).write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        return Path(output_path)

    def __call__(
        self,
        text: str,
        speaker_idx: Optional[str] = None,
        return_type: str = "file",
        filename: Optional[str] = None,
        speed: Optional[float] = None,
        **kwargs,
    ):
        """
        :param str speaker_idx: unused (one voice)
        :param str return_type: "file" or "waveform"
        """
        if return_type == "waveform":
            return self.generate(text, speed)
        if filename is None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
                filename = fp.name
        self.synthesize(text, filename, speed)
        return filename
