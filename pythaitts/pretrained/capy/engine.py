# -*- coding: utf-8 -*-
"""Capy Nano TTS v0.3 inference with NumPy: phoneme encoder, durations, frame decoder, filter vocoder.

Port of capy/engine.js. That version works frame by frame; this one computes a sentence at once.
"""
import json
import struct

import numpy as np

SAMPLE_RATE = 24000
_HOP, _N, _MCEP, _BAP = 300, 1024, 48, 5
_BINS, _PAD, _DIM, _HEADS, _LOOPS = _N // 2 + 1, (_N - _HOP) // 2, 96, 4, 4
_PARAMS = 2 + _MCEP + _BAP


def read_model(data):
    """b"CAPY", uint32 header size, JSON header, tensors (int8 rows with one float32 scale each, or float32)."""
    if data[:4] != b"CAPY":
        raise ValueError("not a Capy model file")
    size = struct.unpack_from("<I", data, 4)[0]
    head, base, weights = json.loads(data[8 : 8 + size]), 8 + size, {}
    for name, shape, kind, at in head["tensors"]:
        n, at = int(np.prod(shape)), base + at
        if kind == "f32":
            w = np.frombuffer(data, "<f4", n, at)
        else:
            rows = shape[0]
            scale = np.frombuffer(data, "<f4", rows, at)
            w = np.frombuffer(data, np.int8, n, at + 4 * rows).reshape(rows, -1) * scale[:, None]
        weights[name] = w.reshape(shape).astype(np.float32)
    return head["config"], weights


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def silu(x):
    return x / (1 + np.exp(-x))


def layer_norm(x, w, b):
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w.reshape(-1) + b.reshape(-1)


def _gelu(x):
    z = np.abs(x) / np.sqrt(2)  # erf by Abramowitz-Stegun 7.1.26
    t = 1 / (1 + 0.3275911 * z)
    poly = (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592
    return x * 0.5 * (1 + np.sign(x) * (1 - poly * t * np.exp(-z * z)))


def _gaussian(n, seed):
    """Repeatable noise, the same numbers as the JavaScript version."""
    k = np.arange(1, n + n % 2 + 1, dtype=np.uint64)
    a = ((seed + k * 0x6D2B79F5) & 0xFFFFFFFF).astype(np.uint32)
    t = (a ^ (a >> 15)) * (a | 1)
    t = (t + (t ^ (t >> 7)) * (t | 61)) ^ t
    u = (t ^ (t >> 14)) / 4294967296.0
    r, angle = np.sqrt(-2 * np.log(1 - u[::2])), 2 * np.pi * u[1::2]
    return np.stack([r * np.cos(angle), r * np.sin(angle)], 1).reshape(-1)[:n]


def _tables():
    """Cepstrum -> log envelope and minimum phase; noise bands -> bins."""

    def mel(f):
        return 2595 * np.log10(1 + f / 700)

    hz = np.arange(_BINS) * SAMPLE_RATE / _N
    env = np.cos(np.pi * np.arange(_MCEP)[:, None] * mel(hz) / mel(SAMPLE_RATE / 2))
    cep = np.fft.irfft(env, _N)
    cep[:, 1 : _N // 2] *= 2
    cep[:, _N // 2 + 1 :] = 0
    phase = -np.fft.rfft(cep).imag
    edge = np.array([0, 1000, 2000, 4000, 8000, 12000])
    mid = (edge[:-1] + edge[1:]) / 2
    band = np.stack([np.interp(hz, mid, row) for row in np.eye(_BAP)])
    return env, phase, band


class Engine:
    """ids, voice -> audio."""

    def __init__(self, data):
        self.config, self.w = read_model(data)
        self._env, self._phase, self._band = _tables()
        self._window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_N) / _N)

    def _linear(self, name, x):
        w = self.w[name + ".weight"]
        return x @ w.reshape(w.shape[0], -1).T + self.w[name + ".bias"]

    def _norm(self, name, x):
        return layer_norm(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def _loop(self, name, x, window, ahead, film=None):
        """One attention block with shared weights, run four times over the sentence."""
        n, hd = len(x), _DIM // _HEADS
        angle = np.arange(n)[:, None] / 10000 ** (np.arange(0, hd, 2) / hd)
        cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)

        def rotate(q):
            a, b = q[..., : hd // 2], q[..., hd // 2 :]
            return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)

        gap = np.arange(n) - np.arange(n)[:, None]
        hidden = (gap <= -window) | (gap > ahead)
        for i in range(_LOOPS):
            t = self._norm(name + ".norm1", x + self.w[name + ".loop_emb"][i].reshape(-1))
            if film is not None:
                t = t * (1 + film[i, 0]) + film[i, 1]
            q, k, v = self._linear(name + ".qkv", t).reshape(n, 3, _HEADS, hd).transpose(1, 2, 0, 3)
            q, k = rotate(q) / np.sqrt(hd), rotate(k)
            score = q @ k.transpose(0, 2, 1)
            score[:, hidden] = -1e9
            sink_k, sink_v = self.w[name + ".sink_k"][i, 0], self.w[name + ".sink_v"][i, 0]
            score = np.concatenate([q @ sink_k.transpose(0, 2, 1), score], -1)
            score = np.exp(score - score.max(-1, keepdims=True))
            score /= score.sum(-1, keepdims=True)
            y = score @ np.concatenate([sink_v, v], 1)
            size = np.sqrt((v * v).sum(-1, keepdims=True)) + 1e-6
            y -= (y * v).sum(-1, keepdims=True) / (size * size) * v  # leave out what the frame already holds
            x = x + self._linear(name + ".out_proj", y.transpose(1, 0, 2).reshape(n, _DIM))
            u = self._linear(name + ".ffn.w_gate_up", self._norm(name + ".norm2", x))
            x = x + self._linear(name + ".ffn.w_down", silu(u[:, : 2 * _DIM]) * u[:, 2 * _DIM :])
        return x

    def _durations(self, enc, pauses, speed):
        """Frames of 12.5 ms for each phoneme."""
        z = self._linear("pred.dur_head.2", silu(self._linear("pred.dur_head.0", enc)))[:, 0]
        d = np.maximum(1, np.rint(np.exp(np.clip(z, 0, 4.5)) / speed)).astype(int)
        for i, ms in pauses.items():
            d[i] = max(1, int(ms / 12.5 + 0.5))
        return d

    def _decode(self, enc, d, speaker):
        """Pitch, voicing, cepstrum, noise bands and free features for each frame."""
        n = int(d.sum())
        j = np.arange(n) - np.repeat(np.cumsum(d) - d, d)
        dd = np.repeat(d, d)
        f = np.where(dd > 1, j / np.maximum(dd - 1, 1), 0.5)
        place = [f, f * f, np.minimum(j, 10) / 10, np.minimum(dd - 1 - j, 10) / 10, np.log(dd), np.tanh(np.arange(n) / 300)]
        x = np.concatenate([np.repeat(enc, d, 0), np.stack(place, 1).astype(np.float32)], 1)
        x = self._linear("pred.dec_in", x) + self._linear("pred.dec_spk_proj", speaker)
        film = self._linear("pred.dec_film.2", silu(self._linear("pred.dec_film.0", speaker)))
        o = self._linear("pred.out_head", self._loop("pred.decoder", x, 122, 4, film.reshape(_LOOPS, 2, _DIM)))
        o[:, 0] = np.clip(o[:, 0] * self.w["pred.lf0_std"] + self.w["pred.lf0_mean"], 3.85, 6.2)
        o[:, 1] = _sigmoid(o[:, 1])
        o[:, 2 : 2 + _MCEP] = o[:, 2 : 2 + _MCEP] * self.w["pred.mcep_std"] + self.w["pred.mcep_mean"]
        o[:, 2 + _MCEP : _PARAMS] = 0.03 + 0.97 * _sigmoid(o[:, 2 + _MCEP : _PARAMS])
        return o

    def _filters(self, o, speaker):
        """Convolutional network: corrections to loudness, phase and noise in each frequency bin."""
        x = o.copy()
        x[:, 0] = (x[:, 0] - 5.2) * 2.5
        x[:, 2 : 2 + _MCEP] *= 0.25
        n = len(x)
        x = np.pad(x, ((3, 1), (0, 0)))
        stem = self.w["voc.stem.0.weight"]
        h = sum(x[t : t + n] @ stem[:, :, t].T for t in range(5)) + self.w["voc.stem.0.bias"]
        h = self._norm("voc.stem.1", h)
        film = self._linear("voc.voc_film.2", silu(self._linear("voc.voc_film.0", speaker))).reshape(4, 2, -1)
        for i, step in enumerate((1, 2, 4, 8)):
            p = "voc.blocks.%d." % i
            past, w = np.pad(h, ((6 * step, 0), (0, 0))), self.w[p + "dwconv.weight"]
            c = sum(past[t * step : t * step + n] * w[:, 0, t] for t in range(7)) + self.w[p + "dwconv.bias"]
            c = self._norm(p + "norm", c) * (1 + film[i, 0]) + film[i, 1]
            h = h + self._linear(p + "pw2", silu(self._linear(p + "pw1", c)))
        raw = self._linear("voc.head", _gelu(self._linear("voc.head0", self._norm("voc.out_norm", h))))
        return raw.reshape(n, 3, _BINS)

    @staticmethod
    def _source(o):
        """A pulse wave that follows the pitch without steps."""
        n = len(o)
        x = np.clip((np.arange(n * _HOP) + 0.5) / _HOP - 0.5, 0, n - 1)
        frames = np.arange(n)
        voiced, f0 = np.interp(x, frames, o[:, 1]), np.exp(np.interp(x, frames, o[:, 0]))
        th = 2 * np.pi * (np.cumsum(f0 / SAMPLE_RATE) % 1)
        r, k = 0.98, np.maximum(1, 0.45 * SAMPLE_RATE / f0)
        whole = np.floor(k)
        rk, ct, c1 = r**whole, np.cos(th), np.cos((whole + 1) * th)
        y = (r * ct - r * r - rk * r * c1 + rk * r * r * np.cos(whole * th)) / (1 - 2 * r * ct + r * r)
        y += (k - whole) * rk * r * c1
        return y / np.sqrt(0.5 * r * r * (1 - rk * rk) / (1 - r * r) + 1e-8) * voiced

    def _spectra(self, x):
        x = np.pad(x, (_PAD, _N))
        return np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, _N)[:: _HOP][: self._frames] * self._window)

    def _vocode(self, o, speaker, seed):
        n = self._frames = len(o)
        raw = self._filters(o, speaker).astype(np.float64)
        o = o[:, :_PARAMS].astype(np.float64)
        mcep, voiced = o[:, 2 : 2 + _MCEP], o[:, 1:2]
        level = np.clip(mcep @ self._env, -12, 6)
        gate = _sigmoid((o[:, 2:3] + 9) * 1.5)
        angle = raw[:, 1] + mcep @ self._phase * float(self.w["voc.min_phase_scale"][0])
        pulse = gate * np.exp(level + np.clip(raw[:, 0], -5, 4)) * np.exp(1j * angle)
        breath = np.clip(o[:, 2 + _MCEP :] @ self._band, 0.03, 1)
        noise = gate * (1 - voiced * (1 - breath)) * np.exp(level + np.clip(raw[:, 2], -5, 4))
        spectrum = self._spectra(self._source(o)) * pulse + self._spectra(_gaussian(n * _HOP, seed)) * noise
        pieces = np.fft.irfft(spectrum, _N) * self._window
        audio, weight = np.zeros(n * _HOP + _N), np.zeros(n * _HOP + _N)
        for i, piece in enumerate(pieces):
            audio[i * _HOP : i * _HOP + _N] += piece
            weight[i * _HOP : i * _HOP + _N] += self._window**2
        audio = audio / np.maximum(weight, 1e-3)
        return np.clip(audio[_PAD : _PAD + n * _HOP], -0.99, 0.99).astype(np.float32)

    def synthesize(self, ids, voice, pauses=None, speed=1.0):
        """pauses: {position: milliseconds}. Returns float32 audio with about 0.3 s of silence at the start."""
        table = self.w["pred.voice_table"][voice]
        enc = self._loop("pred.encoder", self.w["pred.emb.weight"][ids] + table[:_DIM], 60, 2)
        o = self._decode(enc, self._durations(enc, pauses or {}, speed), table[_DIM:])
        return self._vocode(o, table[_DIM:], len(ids))
