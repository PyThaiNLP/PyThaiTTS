# -*- coding: utf-8 -*-
"""Thai and English text -> phoneme ids and pauses, for Capy Nano TTS v0.3.

Port of capy/index.js, thai.js, lexicon.js and pauses.js. Greedy Thai segmentation follows MakHamTTS and
FastThaiG2P (Apache-2.0). Dictionaries, the letter-to-sound network and the pause model are in text.bin.gz.
"""
import json
import math
import re
import struct
import unicodedata

import numpy as np

from pythaitts.pretrained.capy.engine import layer_norm, read_model, silu
from pythaitts.pretrained.capy.english import English, english_numbers
from pythaitts.pretrained.capy.normalize import normalize, prepare

_THAI, _TONE = re.compile("[\u0e01-\u0e4e]"), re.compile("[→↘↑↓↗]")
_MARK = re.compile("[\u0e30\u0e32\u0e33\u0e45\u0e31\u0e34-\u0e3a\u0e47-\u0e4e]")
_ENGLISH = re.compile(r"[A-Za-z]+(?:[ '’\-][A-Za-z]+)*")
_NUMBER = re.compile("(?:ศูนย์|หนึ่ง|เอ็ด|สอง|ยี่|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ|ร้อย|พัน|หมื่น|แสน|ล้าน|จุด)+")
_DIGITS = re.compile("(?:ศูนย์|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า){3,}")
_LETTERS = re.compile(
    "(?:เอฟ|เอช|เอ็ม|เอ็น|เอ็กซ์|เอส|เอ|บี|ซี|ดี|อี|จี|ไอ|เจ|เค|แอล|โอ|พี|คิว|อาร์|ที|ยู|วี|ดับเบิลยู|วาย|แซด)+"
)
# "password abC-12", "รหัสผ่านคือ x9k": the value is spelled out
_CODE = re.compile(
    r"(?:\b(?:password|pass\s*code|passcode|(?:verification|activation|security|product|coupon|promo|access)\s*code"
    r"|OTP|PIN|code)\b|รหัสผ่าน|รหัส(?:\s*(?:OTP|PIN|ยืนยัน|ตรวจสอบ|เปิดใช้งาน|สินค้า|ส่วนลด))?"
    r"(?:\s*ของ(?:คุณ|ท่าน|ลูกค้า)(?=\s*(?:คือ|เป็น|[:：=])))?)\s*(?:คือ|เป็น|:|：|=|is)?\s*[\"“'‘]?"
    r"([A-Za-z0-9][A-Za-z0-9@._\-!#$%&*+]{1,31})",
    re.A | re.I,
)
_NOT_CODE = set("please is are was not wrong incorrect expired reset change forgot required correct your the".split())
_THAI_ABBREV = re.compile(r"(?:^|[^ก-๙.])(?:[ก-ฮ][ะ-์]*[ก-ฮ]{0,3}\.){1,4}\Z")
_EN_ABBREV = re.compile(r"\b(?:mr|mrs|ms|dr|prof|st|vs|etc|no|jr|sr|inc|ltd|co|e\.g|i\.e)\.\Z", re.A | re.I)
_NAMES = dict(
    x.split(":")
    for x in (
        "ก:กอ ข:ขอ ฃ:ขอ ค:คอ ฅ:คอ ฆ:คอ ง:งอ จ:จอ ฉ:ฉอ ช:ชอ ซ:ซอ ฌ:ชอ ญ:ยอ ฎ:ดอ ฏ:ตอ ฐ:ถอ ฑ:ทอ ฒ:ทอ ณ:นอ ด:ดอ ต:ตอ ถ:ถอ "
        "ท:ทอ ธ:ทอ น:นอ บ:บอ ป:ปอ ผ:ผอ ฝ:ฝอ พ:พอ ฟ:ฟอ ภ:พอ ม:มอ ย:ยอ ร:รอ ล:ลอ ว:วอ ศ:สอ ษ:สอ ส:สอ ห:หอ ฬ:ลอ อ:ออ ฮ:ฮอ"
    ).split()
)


def _unpack(data, meta, text=True):
    """Front-coded sorted keys with their values -> dict."""
    keys, values, out, p, key = meta["keys"], meta.get("values"), {}, meta["blocks"] * 4, ""
    while p + 2 < len(data):
        shared, n, v = data[p : p + 3]
        at = p + 3
        p = at + n + v
        key = key[:shared] + "".join([keys[c] for c in data[at : at + n]])
        out[key] = "".join([values[c] for c in data[at + n : p]]) if text else data[at + n : p]
    return out


class _LetterReader:
    """Letters in, sounds out: a convolutional network with CTC output, for words the dictionaries do not have."""

    def __init__(self, data, meta):
        self.w, self.meta = read_model(data)[1], meta
        self.code = {c: i + 1 for i, c in enumerate(meta["letters"])}

    def _linear(self, name, x):
        return x @ self.w[name + ".weight"].reshape(-1, x.shape[-1]).T + self.w[name + ".bias"]

    def _norm(self, name, x):
        return layer_norm(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def read(self, word):
        ids = [self.code[c] for c in word if c in self.code]
        if not ids:
            return ""
        n = len(ids)
        h = self.w["e.weight"][ids]
        for b, step in enumerate(self.meta["dilations"]):
            p = "b.%d." % b
            kernel, wide = self.w[p + "c.weight"].reshape(-1, 5), np.pad(h, ((2 * step, 2 * step), (0, 0)))
            x = sum(wide[k * step : k * step + n] * kernel[:, k] for k in range(5)) + self.w[p + "c.bias"]
            h = h + self._linear(p + "b", silu(self._linear(p + "a", self._norm(p + "n", x))))
        best = self._linear("o", self._norm("n", h)).reshape(n * self.meta["up"], -1).argmax(1)
        return "".join(self.meta["sounds"][c - 1] for c, before in zip(best, [0, *best[:-1]]) if c and c != before)


# Costs of the recovery step, by word length
_COST = [0, 5, 3.5, 1.8, 1, 1]
_COMMON = set("กับ มี ได้ ที่ ให้ และ ของ ใน จะ ไม่ แล้ว คะ ค่ะ ครับ นะ คุณ จาก มา ไป เป็น คือ หรือ ก็ ว่า ผ่าน".split())


class _ThaiReader:
    def __init__(self, words, reader, characters):
        self.words, self.reader, self.characters = words, reader, characters

    def _matches(self, s, i):
        """Ends of the dictionary words that start at i and do not cut a syllable."""
        ends = range(i + 1, min(len(s), i + 32) + 1)
        return [e for e in ends if not (e < len(s) and _MARK.match(s[e])) and s[i:e] in self.words]

    def segment(self, s):
        out, unknown, i = [], False, 0
        while i < len(s):
            found = self._matches(s, i)
            e = found[-1] if found else i + 1
            if not found:
                latin = re.compile("[A-Za-z0-9]*").match(s, i).end()
                if latin > i:
                    e = latin
                else:
                    while e < len(s) and _MARK.match(s[e]):
                        e += 1
                    unknown = unknown or bool(_THAI.match(s[i]))
            out.append(s[i:e])
            i = e
        return self._recover(s) if unknown else out

    def _recover(self, s):
        """Best mix of dictionary words and unknown stretches."""
        n = len(s)
        best = [None] * n + [(0, n)]
        for i in range(n - 1, -1, -1):
            if _MARK.match(s[i]):
                continue
            offers = [(e, 1 if s[i:e] in _COMMON else _COST[min(e - i, 5)]) for e in self._matches(s, i)]
            if _THAI.match(s[i]):
                for e in range(i + 2, min(n, i + 24) + 1):
                    if not _THAI.match(s[e - 1]):
                        break
                    if not (e < n and _MARK.match(s[e])):
                        offers.append((e, 1.5 + 0.5 * (e - i)))
                offers.append((i + 1, 7.5))
            else:
                offers.append((i + 1, 0.1))
            offers = [(best[e][0] + cost, e) for e, cost in offers if best[e]]
            best[i] = min(offers, key=lambda x: x[0]) if offers else None
        out, i = [], 0
        while i < n:
            e = best[i][1] if best[i] else i + 1
            out.append(s[i:e])
            i = e
        return out

    def _word(self, w):
        p = self.characters.get(w) or self.words.get(w)
        if p is None and w in _NAMES:
            return self._word(_NAMES[w])
        return p or (_THAI.search(w) and self.reader.read(w)) or w

    def read(self, s):
        """Normalized text without spaces -> list of phoneme words."""
        return " ".join(self._word(w) for w in self.segment(s)).split()


_NUCLEUS = set("aeiouɔɛɯɤæʌɑɪʊəɜɐIAOWYᵊɚ")


def _syllables(word):
    return max(1, sum(c in _NUCLEUS and not (i and word[i - 1] in _NUCLEUS) for i, c in enumerate(word)))


def _plan_pauses(words, gaps, m):
    """Where to breathe and for how long: {gap: ms}.

    All breaks of a sentence are chosen together by dynamic programming over a small logistic model.
    gaps: "" | "space" typed | "tie" never a pause | "stop" always a pause.
    """
    n = len(gaps)
    if not n:
        return {}
    count = [_syllables(w) for w in words]
    before = [0]
    for c in count:
        before.append(before[-1] + c)
    total, top = before[-1], m["top"]

    def features(j, left, right, around=True):
        a, b = words[j], words[j + 1]
        f = [
            "l%d" % (min(left, 24) >> 1), "r%d" % (min(right, 24) >> 1),
            "lang%d%d" % (bool(_TONE.search(a)), bool(_TONE.search(b))),
            "end" + a[-1], "la%d" % min(count[j], 4), "lb%d" % min(count[j + 1], 4),
        ]  # fmt: skip
        if gaps[j] == "space":
            f.append("sp")
        for key, i in (("a", j), ("b", j + 1), ("p", j - 1), ("q", j + 2)):
            if (around or key in "ab") and 0 <= i < len(words) and words[i] in top:
                f.append(key + "=" + words[i])
        return f

    def score(w, f):
        return sum(w.get(k, 0) for k in f)

    best, came, end = [0.0] + [-1e9] * n, [0] * (n + 1), (-1e9, 0)
    for i in range(n + 1):
        s = best[i]
        for j in range(i, n):
            left, right = before[j + 1] - before[i], total - before[j + 1]
            if gaps[j] == "stop":
                yes, no = 0, -1e6
            elif gaps[j] == "tie" or right <= 2 or left < 2:
                yes, no = -1e6, 0
            else:
                z = m["bias"] + m["b"] + score(m["w"], features(j, left, right))
                yes, no = -math.log1p(math.exp(-z)), -math.log1p(math.exp(z))
            if s + yes > best[j + 1]:
                best[j + 1], came[j + 1] = s + yes, i
            s += no
        if s > end[0]:
            end = (s, i)
    cuts, i = [], end[1]
    while i > 0:
        cuts.insert(0, i - 1)
        i = came[i]
    out = {}
    for q, j in enumerate(cuts):
        left = before[j + 1] - (before[cuts[q - 1] + 1] if q else 0)
        right = (before[cuts[q + 1] + 1] if q + 1 < len(cuts) else total) - before[j + 1]
        z = m["b"] + score(m["w"], features(j, left, total - before[j + 1]))
        length = m["lb"] + m["lw"].get("z", 0) * min(3, max(-3, z)) + score(m["lw"], features(j, left, right, False))
        out[j] = min(550, max(150, math.exp(m["mu"] + (length - m["mu"]) * m["st"])))
    return out


def split_sentences(text):
    """Sentences ready to speak; very long ones are cut at spaces the writer typed."""
    text = re.sub("[\u200b-\u200d\ufeff]", "", unicodedata.normalize("NFC", text)).replace("\r", "")
    found = []
    for line in re.split("\n+", text):
        line, start = re.sub(r"\s", " ", line), 0
        for m in re.finditer("[.!?…。！？]+[\"”')\\]]*(?=\\s|\\Z)|[!?…。！？]+(?=[\u0e01-\u0e4e])", line):
            head = line[start : m.start() + 1]
            if m[0] == "." and (_THAI_ABBREV.search(head) or _EN_ABBREV.search(head)):
                continue
            found.append(line[start : m.end()])
            start = m.end()
        found.append(line[start:])
    out = []
    for s in (s.strip() for s in found):
        if not re.search("[\u0e01-\u0e5bA-Za-z0-9]", s):
            continue
        if len(s) <= 220:
            out.append(s)
            continue
        pieces = [""]
        for w in re.split(r"(?<=\s)", s):
            if pieces[-1] and len(pieces[-1]) + len(w) > 200:
                pieces.append("")
            pieces[-1] += w
        out += pieces
    return out


class _Reading:
    """Phoneme words of a sentence as they are collected."""

    def __init__(self, vocab):
        self.vocab, self.words, self.gaps, self.gap, self.end = vocab, [], [], "", ""

    def add(self, words, first=""):
        for i, w in enumerate(words):
            if re.fullmatch("[,—;:]", w):
                self.gap = "stop"
            elif re.fullmatch("[.?!…]+", w):
                self.end = "?" if "?" in w else "."
            else:
                s = "".join(c for c in w if c in self.vocab and c not in " ,—?!")
                if s:
                    if self.words:
                        self.gaps.append(self.gap or ("" if i else first))
                    self.words.append(s)
                    self.gap = self.end = ""


class TextFrontEnd:
    """One sentence -> phoneme ids and pauses."""

    def __init__(self, data):
        size = struct.unpack_from("<I", data)[0]
        head = json.loads(data[4 : 4 + size])

        def part(name):
            at, n = head["parts"][name]
            return data[4 + size + at : 4 + size + at + n]

        reader = _LetterReader(part("letters"), head["letters"])
        self.vocab, self.pauses = head["vocab"], dict(head["pauses"], top=set(head["pauses"]["top"]))
        self.thai = _ThaiReader(_unpack(part("thai"), head["thai"]), reader, head["characters"])
        weights = _unpack(part("tags"), head["tagKeys"], text=False)
        self.english = English(_unpack(part("english"), head["english"]), weights, head["tags"], reader)

    def _read_thai(self, r, piece, code=False):
        chunks = normalize(piece).split()
        for i, x in enumerate(chunks):
            before = chunks[i - 1] if i else ""
            digits = bool(_DIGITS.fullmatch(x))
            letters = bool(_LETTERS.fullmatch(x))
            found, spelled = self.thai.read(x), digits or letters
            if code and i and len(chunks) > 4 and i % 3 == 0 and len(chunks) - i > 1:
                r.gap = "stop"
            if digits and i and _DIGITS.fullmatch(before):
                r.gap = "stop"
            if not i:
                first = ""
            elif code or (spelled and _LETTERS.fullmatch(before)):
                first = "tie"
            else:
                first = "" if _NUMBER.fullmatch(x) or _NUMBER.fullmatch(before) else "space"
            r.add(found, first)
            if spelled or code:  # digits in groups of three, no pause inside a group
                for k in range(1, min(len(found) - 1, len(r.gaps)) + 1):
                    grouped = digits and len(found) > 5 and k > 1 and (len(found) - k) % 3 == 0
                    r.gaps[-k] = "stop" if grouped else "tie"

    def _read(self, r, s):
        if re.fullmatch("[A-Za-z]", s.strip()):
            return self._read_thai(r, s.strip())
        last = 0
        for m in _ENGLISH.finditer(s):
            self._read_thai(r, s[last : m.start()])
            r.add(self.english(m[0].replace("’", "'")).split())
            last = m.end()
        self._read_thai(r, s[last:])

    @staticmethod
    def _spell_code(m):
        if m[1].lower() in _NOT_CODE or not re.search("[0-9]", m[1]):
            return m[0]
        spelled = ""
        for i, c in enumerate(c for c in m[1] if re.match("[A-Za-z0-9]", c)):
            spelled += (", " if i and i % 3 == 0 else " ") + c.upper()
        return m[0][: -len(m[1])] + spelled.strip()

    def read(self, sentence):
        text, r, last = prepare(sentence), _Reading(self.vocab), 0
        if not _THAI.search(text):
            text = _CODE.sub(self._spell_code, text)
            if re.search("[A-Za-z]{2}", text):
                text = english_numbers(text)
        else:
            for m in _CODE.finditer(text):
                value, at = m[1], m.start(1)
                trigger = re.sub(r"[:：=]|\bis\b", " ", m[0][: -len(value)].lower(), flags=re.A).strip()
                if (
                    at < last
                    or value.lower() in _NOT_CODE
                    or (trigger == "code" and not re.search(r"[0-9A-Z@._\-!#$%&*+]", value))
                    or (re.fullmatch("[a-z]+", value) and not re.search("ผ่าน|password|pass", trigger))
                ):
                    continue
                self._read(r, text[last:at])
                self._read_thai(r, " ".join(re.findall("[A-Za-z0-9]", value)), code=True)
                last = m.end()
        self._read(r, text[last:])
        return r

    def encode(self, sentence):
        """-> (ids, {position: pause in ms}, phonemes)"""
        r = self.read(sentence)
        plan = _plan_pauses(r.words, r.gaps, self.pauses)
        phonemes, pauses = "", {}
        for i, w in enumerate(r.words):
            if i:
                ms = plan.get(i - 1)
                if ms is not None:
                    pauses[len(phonemes) + 1] = ms
                phonemes += " " if ms is None else "—" if ms >= 300 else ","
                if r.gaps[i - 1] == "stop" and not _TONE.search(w + r.words[i - 1]):
                    phonemes += "  "  # English commas are written this way in the training text
            phonemes += w
        if r.end and r.words and not _TONE.search(r.words[-1]):
            phonemes += " " + r.end
        return [0] + [self.vocab[c] for c in phonemes] + [0], pauses, phonemes
