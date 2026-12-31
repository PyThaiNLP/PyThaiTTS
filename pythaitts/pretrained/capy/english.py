# -*- coding: utf-8 -*-
"""English words and numbers -> phonemes, for Capy Nano TTS v0.3.

Port of capy/english.js and capy/numbers-en.js, which condense misaki (hexgrad) and misaki-js (Crealika),
both Apache-2.0: the same lexicon rules, endings, stress and function words, with a pruned tagger.
"""
import re

_P1, _P2 = "ˈ", "ˌ"
_VOWELS, _CONSONANTS = set("AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ"), set("bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ")
_TAUS, _DIPHTHONGS = set("AIOWYiuæɑəɛɪɹʊʌ"), set("AIOQWYʤʧ")


def _cap(s):
    return s[:1].upper() + s[1:].lower()


def _alpha(s):
    return re.fullmatch("[A-Za-z]+", s) is not None


def _parent(tag):
    for start, name in (("VB", "VERB"), ("NN", "NOUN"), ("ADV", "ADV"), ("RB", "ADV"), ("ADJ", "ADJ"), ("JJ", "ADJ")):
        if tag and tag.startswith(start):
            return name
    return tag


def _stress(ps, stress):
    if stress is None:
        return ps
    stressed = _P1 in ps or _P2 in ps

    def mark(symbol):  # stress marks stand right before their vowel
        c = symbol + ps
        if not any(x in _VOWELS for x in c):
            return ps
        order = []
        for i, x in enumerate(c):
            at = next((k for k in range(i, len(c)) if c[k] in _VOWELS), None) if x in (_P1, _P2) else None
            order.append((i if at is None else at - 0.5, x))
        return "".join(x for _, x in sorted(order))

    if stress < -1:
        return ps.replace(_P1, "").replace(_P2, "")
    if stress == -1 or (stress in (0, -0.5) and _P1 in ps):
        return ps.replace(_P2, "").replace(_P1, _P2)
    if 0 <= stress <= 1 and not stressed:
        return mark(_P2)
    if stress >= 1 and _P1 not in ps and _P2 in ps:
        return ps.replace(_P2, _P1)
    if stress > 1 and not stressed:
        return mark(_P1)
    return ps


def _plural(p):
    return p + ("s" if p[-1] in "ptkfθ" else "ᵻz" if p[-1] in "szʃʒʧʤ" else "z")


class _Context:
    """What follows the word: a vowel (True), a consonant (False) or nothing (None), and whether it is "to"."""

    vowel, to = None, False


class _Lexicon:
    def __init__(self, words, guess):
        self.words, self.guess = words, guess

    def entry(self, word):
        """(in the main list, phonemes or {tag: phonemes}) or None."""
        v = self.words.get(word)
        if v is None and len(word) > 1:
            if word == word.lower():
                v = self.words.get(_cap(word))
            elif word == _cap(word):
                v = self.words.get(word.lower())
        if v is None:
            return None
        if v == "":  # a common word that the letter-to-sound network reads correctly
            return True, self.guess(word)
        gold = v[0] != "~"
        v = v if gold else v[1:]
        return gold, dict(x.split("=") for x in v.split("|")) if "=" in v else v

    def gold(self, word):
        e = self.entry(word)
        return e[1] if e and e[0] else None

    def spell(self, word):
        s = ""
        for c in filter(_alpha, word):
            p = self.gold(c.upper())
            if p is None:
                return None
            s += p
        s = _stress(s, 0)
        i = s.rfind(_P2)
        return s if i < 0 else s[:i] + _P1 + s[i + 1 :]

    def special(self, word, tag, stress, ctx):
        t, lower = tag or "", word.lower()
        if word == "IT":
            return self.spell(word)
        if lower == "a":
            return "ɐ" if tag == "DT" else "ˈA"
        if word in ("am", "Am", "AM"):
            if t.startswith("NN"):
                return self.spell(word)
            return self.gold("am") if ctx.vowel is None or word != "am" or (stress or 0) > 0 else "ɐm"
        if word in ("an", "An", "AN"):
            return self.spell(word) if word == "AN" and t.startswith("NN") else "ɐn"
        if word == "I" and tag == "PRP":
            return _P2 + "I"
        if word in ("by", "By", "BY") and _parent(tag) == "ADV":
            return "bˈI"
        if word in ("to", "To") or (word == "TO" and t in ("TO", "IN")):
            return self.gold("to") if ctx.vowel is None else "tʊ" if ctx.vowel else "tə"
        if word in ("in", "In") or (word == "IN" and tag != "NNP"):
            return (_P1 if ctx.vowel is None or tag != "IN" else "") + "ɪn"
        if word in ("the", "The") or (word == "THE" and tag == "DT"):
            return "ði" if ctx.vowel else "ðə"
        if tag == "IN" and lower == "vs":
            return self.look("versus", None, None, ctx)
        if word in ("used", "Used", "USED"):
            return self.gold("used")["VBD" if t in ("VBD", "JJ") and ctx.to else "DEFAULT"]
        return None

    def known(self, word):
        if self.entry(word):
            return True
        return _alpha(word) and (
            len(word) == 1
            or (word == word.upper() and self.gold(word.lower()) is not None)
            or word[1:] == word[1:].upper()
        )

    def look(self, word, tag, stress, ctx):
        name = False
        if word == word.upper() and self.gold(word) is None:
            word, name = word.lower(), tag == "NNP"
        e = self.entry(word)
        ps = e[1] if e and (e[0] or not name) else None
        if isinstance(ps, dict):
            if ctx.vowel is None and ps.get("None"):
                tag = "None"
            elif tag not in ps:
                tag = _parent(tag)
            ps = ps.get(tag, ps.get("DEFAULT")) or None
        if not ps or (name and _P1 not in ps):
            s = self.spell(word)
            if s is not None:
                return s
            if name:
                return None
        return None if ps is None else _stress(ps, stress)

    def ending(self, word, tag, stress, ctx):
        n, end = len(word), word.endswith

        def stem(cut, add=""):
            s = word[:-cut] + add
            return s if self.known(s) else None

        if n > 2 and end("s"):
            s = not end("ss") and stem(1)
            s = s or ((end("'s") or (n > 4 and end("es") and not end("ies"))) and stem(2))
            s = s or (n > 4 and end("ies") and stem(3, "y"))
            p = s and self.look(s, tag, stress, ctx)
            if p:
                return _plural(p)
        if n > 3 and end("d"):
            s = (not end("dd") and stem(1)) or (n > 4 and end("ed") and not end("eed") and stem(2))
            p = s and self.look(s, tag, stress, ctx)
            if p:
                z = p[-1]
                if z in "pkfθʃsʧ":
                    return p + "t"
                if z == "d":
                    return p + "ᵻd"
                if z != "t":
                    return p + "d"
                if len(p) < 2:
                    return p + "ɪd"
                return p[:-1] + "ɾᵻd" if p[-2] in _TAUS else p + "ᵻd"
        if n > 4 and end("ing"):
            s = (n > 5 and stem(3)) or stem(3, "e")
            s = s or (n > 5 and re.search(r"([bcdgklmnprstvxz])\1ing$|cking$", word) and stem(4))
            p = s and self.look(s, tag, 0.5 if stress is None else stress, ctx)
            if p:
                return p[:-1] + "ɾɪŋ" if len(p) > 1 and p[-1] == "t" and p[-2] in _TAUS else p + "ɪŋ"
        return None

    def word(self, word, tag, ctx):
        lower, upper = word.lower(), word.upper()
        stress = None if word == lower else 2 if word == upper else 0.5
        special = self.special(word, tag, stress, ctx)
        if special is not None:
            return special
        if (
            len(word) > 1
            and _alpha(word.replace("'", ""))
            and word != lower
            and (tag != "NNP" or len(word) > 7)
            and not self.entry(word)
            and (word == upper or word[1:] == lower[1:])
            and (self.entry(lower) or self.ending(lower, tag, stress, ctx))
        ):
            word = lower
        if self.known(word):
            return self.look(word, tag, stress, ctx)
        if word.endswith("s'") and self.known(word[:-2] + "'s"):
            return self.look(word[:-2] + "'s", tag, stress, ctx)
        if word.endswith("'") and self.known(word[:-1]):
            return self.look(word[:-1], tag, stress, ctx)
        return self.ending(word, tag, stress, ctx)


def _shape(word):
    out = ""
    for c in word:
        s = "X" if c != c.lower() else "x" if c != c.upper() else c
        if not (len(out) > 2 and out.endswith(s * 3)):
            out += s
    return out


class _Tagger:
    """Averaged perceptron for parts of speech; needed for words such as "read" and "the"."""

    def __init__(self, weights, info):
        self.weights, self.tags, self.unit = weights, info["tags"], info["unit"]
        self.fixed = {w: t for t, words in info["tagdict"].items() for w in words.split(" ")}
        self.marks = {".", ",", ":", "``", "''", "-LRB-", "-RRB-", "HYPH", "NFP", "$", "#"}

    def __call__(self, words):
        a, b, out = "-START-", "-START2-", []
        row = ["-START-", "-START2-"] + words + ["-END-", "-END2-"]
        for i, w in enumerate(words):
            tag = self.fixed.get(w)
            if not tag:
                n, following = w.lower(), row[i + 3]
                score = [0.0] * len(self.tags)
                for f in (
                    "b", "w " + n, "s3 " + n[-3:], "s2 " + n[-2:], "sh " + _shape(w), "t1 " + a, "t12 %s %s" % (a, b),
                    "w1 " + row[i + 1].lower(), "n1 " + following.lower(), "n1sh " + _shape(following),
                ):  # fmt: skip
                    r = self.weights.get(f, b"")
                    for k in range(0, len(r), 2):
                        score[r[k]] += (r[k + 1] - 256 if r[k + 1] > 127 else r[k + 1]) * self.unit
                letters = re.search("[A-Za-z]", w)
                usable = [k for k, t in enumerate(self.tags) if not (letters and t in self.marks)]
                tag = self.tags[max(usable, key=lambda k: (score[k], k))]
            b, a = a, tag
            out.append(tag)
        return out


_PARTS = re.compile(
    r"^['‘’]+|[A-Z](?=[A-Z][a-z])|[-_]+|['‘’]{2,}|[A-Za-z]*?(?:['‘’][A-Za-z])*?[a-z](?=[A-Z])"
    r"|[A-Za-z]+(?:['‘’][A-Za-z])*|[^-_A-Za-z'‘’\d]|['‘’]+$",
    re.A,
)


class _Token:
    def __init__(self, text, tag, ph=None):
        self.text, self.tag, self.ph = text, tag, ph


class English:
    """Calling it with letters, spaces, apostrophes and hyphens gives phoneme words separated by spaces."""

    def __init__(self, words, weights, tags, reader):
        self.reader = reader
        self.lexicon, self.tagger = _Lexicon(words, self.guess), _Tagger(weights, tags)

    def guess(self, word):
        return self.reader.read(re.sub("[^a-z']", "", word.lower()))

    def fallback(self, word):
        m = re.match(r"(.*[a-z])'s\Z", word, re.I)
        p = self.guess(m[1] if m else word)
        return (_plural(p) if m else p) if p else self.lexicon.spell(word) or ""

    def _words(self, span):
        """Hyphens and contractions are separate for the tagger and glued together again for the lexicon."""
        tokens = []
        for w in span.split():
            parts = []
            for p in re.split("(?<=[A-Za-z])(-)(?=[A-Za-z])", w):
                if p.lower() == "cannot":
                    parts += [p[:3], p[3:]]
                else:
                    parts += filter(None, re.split(r"(?<=[A-Za-z])(n't|'s|'re|'ve|'ll|'d|'m)\Z", p, flags=re.I))
            tokens += [(p, i == len(parts) - 1) for i, p in enumerate(parts)]
        words, joined = [], False
        for (text, last), tag in zip(tokens, self.tagger([t for t, _ in tokens])):
            subs = _PARTS.findall(text)
            for j, s in enumerate(subs):
                token = _Token(s, tag, "—" if tag == ":" and s == "-" else None)
                if joined:
                    words[-1].append(token)
                else:
                    words.append([token])
                joined = not (last and j == len(subs) - 1)
        return words

    def __call__(self, span):
        words, ctx = self._words(span), _Context()

        def passed(ph, text, tag):
            for c in ph or "":
                if c in _VOWELS or c in _CONSONANTS or c == "—":
                    ctx.vowel = None if c == "—" else c in _VOWELS
                    break
            ctx.to = text in ("to", "To") or (text == "TO" and tag in ("TO", "IN"))

        for w in reversed(words):
            if len(w) == 1:
                k = w[0]
                if k.ph is None:
                    k.ph = self.lexicon.word(k.text, k.tag, ctx)
                if k.ph is None:
                    k.ph = self.fallback(k.text)
                passed(k.ph, k.text, k.tag)
                continue
            left, right, whole = 0, len(w), False
            while left < right:  # the longest known run that ends at `right`
                part = w[left:right]
                text = "".join(x.text for x in part)
                tag = max(part, key=lambda x: sum(1 if c == c.lower() else 2 for c in x.text)).tag
                ph = None if any(x.ph is not None for x in part) else self.lexicon.word(text, tag, ctx)
                if ph is not None:
                    for x in part:
                        x.ph = ""
                    part[0].ph = ph
                    passed(ph, text, tag)
                    left, right = 0, left
                elif left + 1 < right:
                    left += 1
                else:
                    left, right = 0, right - 1
                    if w[right].ph is None:
                        if not re.fullmatch("['\\-_‘’]*", w[right].text):
                            whole = True
                            break
                        w[right].ph = ""
            if whole:
                for x in w:
                    x.ph = ""
                w[0].ph = self.fallback("".join(x.text for x in w))
            else:
                _soften(w)
        out = " ".join("".join(x.ph or "" for x in w) for w in words)
        return " ".join(out.replace("ɾ", "T").replace("ʔ", "t").split())


def _soften(w):
    """Compounds keep the main stress of about half of their parts."""
    k = [(int(_P1 in x.ph), sum(2 if c in _DIPHTHONGS else 1 for c in x.ph), i) for i, x in enumerate(w) if x.ph]
    if len(k) == 2 and len(w[k[0][2]].text) == 1:
        weak = k[1:]
    elif len(k) < 2 or sum(x[0] for x in k) <= (len(k) + 1) // 2:
        return
    else:
        weak = sorted(k)[: len(k) // 2]
    for _, _, i in weak:
        w[i].ph = _stress(w[i].ph, -0.5)


# ---------------------------------------------------------------- numbers in English-only text
_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
_TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINALS = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
    "twelve": "twelfth",
}  # fmt: skip
_N = r"\d[\d,]*(?:\.\d+)?"


def _cardinal(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else "")
    for value, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= value:
            return _cardinal(n // value) + " " + name + (" " + _cardinal(n % value) if n % value else "")


def _digits(s):
    return " ".join(_ONES[int(c)] for c in s)


def _ordinal(n):
    head, space, last = _cardinal(n).rpartition(" ")
    return head + space + _ORDINALS.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")


def _year(n):
    a, b = divmod(n, 100)
    if 2000 <= n < 2010:
        return _cardinal(n)
    return _cardinal(a) + " " + ("hundred" if b == 0 else "oh " + _ONES[b] if b < 10 else _cardinal(b))


def _number(s):
    whole, _, part = s.replace(",", "").partition(".")
    plain = len(whole) > 12 or (len(whole) > 1 and whole[0] == "0")
    return (_digits(whole) if plain else _cardinal(int(whole))) + (" point " + _digits(part) if part else "")


def _money(m):
    whole, _, part = m[2].replace(",", "").partition(".")
    unit = {"$": "dollar", "€": "euro", "£": "pound", "฿": "baht"}[m[1]]
    cents = " and " + _cardinal(int(part)) if len(part) == 2 and int(part) else ""
    return _number(whole) + " " + unit + ("" if whole == "1" or m[1] == "฿" else "s") + cents


def _clock(m):
    minutes = m[2]
    tail = " o'clock" if minutes == "00" else " oh " + _ONES[int(minutes)] if minutes[0] == "0" else " " + _cardinal(int(minutes))
    return _cardinal(int(m[1])) + tail


def english_numbers(s):
    for pattern, to in (
        (r"\b\d{2,4}(?:[-.]\d{3,4}){2}\b", lambda m: ", ".join(_digits(p) for p in re.split("[-.]", m[0]))),
        (r"([$€£฿])\s?(" + _N + ")", _money),
        (r"\b([01]?\d|2[0-3]):([0-5]\d)\b", _clock),
        (r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: _ordinal(int(m[1]))),
        ("(" + _N + r")\s?%", r"\1 percent"),
        (r"(\d)\s?[-–]\s?(?=\d)", r"\1 to "),
        (r"(?<![\d.,])(1[1-9]\d\d|20\d\d)(?![\d,]|\.\d)", lambda m: _year(int(m[0]))),
        (_N, lambda m: _number(m[0])),
        ("&", " and "),
        ("@", " at "),
        (r"\+", " plus "),
    ):
        s = re.sub(pattern, to, s, flags=re.A)
    return s
