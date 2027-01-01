# -*- coding: utf-8 -*-
"""Text normalization of Capy Nano TTS v0.3: numbers, dates, times, phone numbers, codes, units, abbreviations.

Python port of capy/normalize.js, which is based on the MakHamTTS normalizer
(PyThaiNLP / Wannaphong Phatthiyaphaibun, Apache-2.0).
"""
import re
import unicodedata

_THAI_DIGITS = {
    "0": "ศูนย์",
    "1": "หนึ่ง",
    "2": "สอง",
    "3": "สาม",
    "4": "สี่",
    "5": "ห้า",
    "6": "หก",
    "7": "เจ็ด",
    "8": "แปด",
    "9": "เก้า",
}
_THAI_NUMERAL_MAP = {
    "๐": "0", "๑": "1", "๒": "2", "๓": "3", "๔": "4",
    "๕": "5", "๖": "6", "๗": "7", "๘": "8", "๙": "9",
}
_LETTER_TO_THAI = {
    "A": "เอ", "B": "บี", "C": "ซี", "D": "ดี", "E": "อี",
    "F": "เอฟ", "G": "จี", "H": "เอช", "I": "ไอ", "J": "เจ",
    "K": "เค", "L": "แอล", "M": "เอ็ม", "N": "เอ็น", "O": "โอ",
    "P": "พี", "Q": "คิว", "R": "อาร์", "S": "เอส", "T": "ที",
    "U": "ยู", "V": "วี", "W": "ดับเบิลยู", "X": "เอ็กซ์",
    "Y": "วาย", "Z": "แซด",
}
_ABBREVIATIONS = {
    # Months
    "ม.ค.": "มกราคม", "ก.พ.": "กุมภาพันธ์", "มี.ค.": "มีนาคม",
    "เม.ย.": "เมษายน", "พ.ค.": "พฤษภาคม", "มิ.ย.": "มิถุนายน",
    "ก.ค.": "กรกฎาคม", "ส.ค.": "สิงหาคม", "ก.ย.": "กันยายน",
    "ต.ค.": "ตุลาคม", "พ.ย.": "พฤศจิกายน", "ธ.ค.": "ธันวาคม",
    # Eras
    "พ.ศ.": "พุทธศักราช", "ค.ศ.": "คริสต์ศักราช",
    # Titles
    "น.ส.": "นางสาว", "นส.": "นางสาว",
    "ผศ.": "ผู้ช่วยศาสตราจารย์", "รศ.": "รองศาสตราจารย์",
    "ดร.": "ด็อกเตอร์",
    "นพ.": "นายแพทย์", "พญ.": "แพทย์หญิง",
    "ทพ.": "ทันตแพทย์", "ทพญ.": "ทันตแพทย์หญิง",
    "น.สพ.": "นายสัตวแพทย์", "สพ.ญ.": "สัตวแพทย์หญิง",
    "ภก.": "เภสัชกร", "ภญ.": "เภสัชกรหญิง",
    "ทนพ.": "เทคนิคการแพทย์", "กภ.": "กายภาพบำบัด",
    # Army
    "พล.อ.": "พลเอก", "พล.ท.": "พลโท", "พล.ต.": "พลตรี",
    "พ.อ.": "พันเอก", "พ.ท.": "พันโท", "พ.ต.": "พันตรี",
    "ร.อ.": "ร้อยเอก", "ร.ท.": "ร้อยโท", "ร.ต.": "ร้อยตรี",
    "จ.ส.อ.": "จ่าสิบเอก", "จ.ส.ท.": "จ่าสิบโท", "จ.ส.ต.": "จ่าสิบตรี",
    "ส.อ.": "สิบเอก", "ส.ท.": "สิบโท", "ส.ต.": "สิบตรี",
    # Police
    "พล.ต.อ.": "พลตำรวจเอก", "พล.ต.ท.": "พลตำรวจโท", "พล.ต.ต.": "พลตำรวจตรี",
    "พ.ต.อ.": "พันตำรวจเอก", "พ.ต.ท.": "พันตำรวจโท", "พ.ต.ต.": "พันตำรวจตรี",
    "ร.ต.อ.": "ร้อยตำรวจเอก", "ร.ต.ท.": "ร้อยตำรวจโท", "ร.ต.ต.": "ร้อยตำรวจตรี",
    "ด.ต.": "ดาบตำรวจ",
    # Navy
    "พล.ร.อ.": "พลเรือเอก", "พล.ร.ท.": "พลเรือโท", "พล.ร.ต.": "พลเรือตรี",
    "น.อ.": "นาวาเอก", "น.ท.": "นาวาโท", "น.ต.": "นาวาตรี",
    "พ.จ.อ.": "พันจ่าเอก", "พ.จ.ท.": "พันจ่าโท", "พ.จ.ต.": "พันจ่าตรี",
    "จ.อ.": "จ่าเอก", "จ.ท.": "จ่าโท", "จ.ต.": "จ่าตรี",
    # Air Force
    "พล.อ.อ.": "พลอากาศเอก", "พล.อ.ท.": "พลอากาศโท", "พล.อ.ต.": "พลอากาศตรี",
    "พ.อ.อ.": "พันจ่าอากาศเอก", "พ.อ.ท.": "พันจ่าอากาศโท", "พ.อ.ต.": "พันจ่าอากาศตรี",
    # Royal & Noble
    "ม.จ.": "หม่อมเจ้า", "ม.ร.ว.": "หม่อมราชวงศ์", "ม.ล.": "หม่อมหลวง",
    # Common
    "กทม.": "กรุงเทพมหานคร",
    "รร.": "โรงเรียน", "ร.ร.": "โรงเรียน",
    "รพ.": "โรงพยาบาล", "ร.พ.": "โรงพยาบาล",
    "บจก.": "บริษัทจำกัด",
    "ฯลฯ": "เป็นต้น",
}
_SYMBOLS = {
    "%": "เปอร์เซ็นต์",
    "°C": "องศาเซลเซียส",
    "°F": "องศาฟาเรนไฮต์",
    "°": "องศา",
    "@": " แอท ",
    "/": " ทับ ",
    "&": " และ ", "+": " บวก ", "=": " เท่ากับ ",
}
_ENGLISH_ABBREVS = {
    "thb": "บาท", "usd": "ดอลลาร์", "eur": "ยูโร",
    "vat": "แวต", "pin": "พิน",
    "ram": "แรม", "wifi": "ไวไฟ", "otp": "โอทีพี",
    "covid": "โควิด", "fifa": "ฟีฟ่า",
    "line": "ไลน์", "facebook": "เฟซบุ๊ก", "instagram": "อินสตาแกรม",
    "amazon": "อมาซอน", "twitter": "ทวิตเตอร์",
    "google": "กูเกิล", "youtube": "ยูทูบ", "tiktok": "ติ๊กต็อก",
    "gmail": "จีเมล", "hotmail": "ฮอตเมล",
    "email": "อีเมล", "com": "คอม", "net": "เน็ต",
    "app": "แอป", "lazada": "ลาซาด้า", "shopee": "ช้อปปี้",
    "grab": "แกร็บ", "uber": "อูเบอร์", "whatsapp": "วอทส์แอป",
    "paypal": "เพย์พาล", "promptpay": "พร้อมเพย์", "truemoney": "ทรูมันนี่",
}
_UNITS = {
    "km": "กิโลเมตร", "cm": "เซนติเมตร", "mm": "มิลลิเมตร", "ml": "มิลลิลิตร",
    "kwh": "กิโลวัตต์ชั่วโมง", "kw": "กิโลวัตต์",
    "mb": "เมกะไบต์", "gb": "กิกะไบต์", "tb": "เทราไบต์", "kb": "กิโลไบต์",
    "mbps": "เมกะบิตต่อวินาที",
    "กม.": "กิโลเมตร", "ซม.": "เซนติเมตร", "มม.": "มิลลิเมตร",
    "ตร.กม.": "ตารางกิโลเมตร", "ตร.ม.": "ตารางเมตร", "ตร.ซม.": "ตารางเซนติเมตร",
    "ตร.มม.": "ตารางมิลลิเมตร", "ตร.ว.": "ตารางวา",
    "ลบ.ม.": "ลูกบาศก์เมตร", "ลบ.ซม.": "ลูกบาศก์เซนติเมตร", "มล.": "มิลลิลิตร", "กล.": "กิโลลิตร",
    "กก.": "กิโลกรัม", "มก.": "มิลลิกรัม",
    "kg": "กิโลกรัม", "mg": "มิลลิกรัม",
}
_EMAIL_SEPARATORS = { "@": " แอท ", ".": " ดอท ", "-": " ขีด ", "_": " ขีดล่าง " }
_EMAIL_WORDS = {
    "gmail": "จีเมล", "hotmail": "ฮอตเมล", "yahoo": "ยาฮู",
    "outlook": "เอาต์ลุก", "com": "คอม", "net": "เน็ต", "org": "ออร์ก",
    "mail": "เมล", "email": "อีเมล",
}


def _any(words):
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


def _re(pattern, flags=0):
    return re.compile(pattern, re.A | flags)


_SYMBOL = _re(_any(_SYMBOLS))
_ENGLISH = _re(r"\b(" + _any(_ENGLISH_ABBREVS) + r")\b", re.I)
_UNIT = _re(r"(?<=\d)\s*(" + _any(_UNITS) + ")")
_ABBREV = _re(_any(_ABBREVIATIONS))
_TIME = _re(r"\b(\d{1,2}):(\d{2})(?:\s*(?:นาฬิกา|น\.))?")
_EMAIL = _re(r"[A-Za-z0-9._-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE = _re(r"\b\d{2,4}[-.]\d{3,4}[-.]\d{3,4}\b")
_ALPHANUM = _re(r"\b(?:[A-Za-z]+-?\d+[-\dA-Za-z]*|\d+-?[A-Za-z]+[-\dA-Za-z]*)\b")
_COMMA_NUMBER = _re(r"-?\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b")
_NUMBER = _re(r"-?\b\d+(?:\.\d+)?\b")
_LONG_CODE = _re(r"(?<![\d-])\d+(?:-\d+){2,}(?![\d-])")
_DATE = _re(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}-\d{1,2}-\d{4}")
_MAIYAMOK = _re(r"([^\sๆ]+?)(\s*)((?:ๆ\s*)+)")

_MONTHS = (
    "มกราคม กุมภาพันธ์ มีนาคม เมษายน พฤษภาคม มิถุนายน "
    "กรกฎาคม สิงหาคม กันยายน ตุลาคม พฤศจิกายน ธันวาคม"
).split()
_CURRENCY = {"฿": "บาท", "$": "ดอลลาร์", "€": "ยูโร", "£": "ปอนด์", "¥": "เยน"}


def _group(n):
    out = ""
    rest = n
    for place, name in ((100000, "แสน"), (10000, "หมื่น"), (1000, "พัน"), (100, "ร้อย"), (10, "สิบ"), (1, "")):
        digit, rest = divmod(rest, place)
        if not digit:
            continue
        if place == 1 and digit == 1 and n > 1:
            out += "เอ็ด"
        elif place == 10 and digit <= 2:
            out += "ยี่สิบ" if digit == 2 else "สิบ"
        else:
            out += _THAI_DIGITS[str(digit)] + name
    return out


def _integer(n):
    if n == 0:
        return "ศูนย์"
    if n < 0:
        return "ลบ" + _integer(-n)
    parts, millions = [], 0
    while n:
        n, group = divmod(n, 1000000)
        if group:
            parts.append(_group(group) + "ล้าน" * millions)
        millions += 1
    return "".join(reversed(parts))


def _digits(s):
    return "".join(_THAI_DIGITS.get(c, c) for c in s)


def _decimal(s):
    whole, dot, part = s.partition(".")
    return _integer(int(whole)) + ("จุด" + _digits(part) if dot else "")


def _letters(s):
    return "".join(_LETTER_TO_THAI.get(c.upper(), c) for c in s)


def _email(m):
    out = ""
    for token in re.split(r"([@.\-_])", m[0]):
        if token in _EMAIL_SEPARATORS:
            out += _EMAIL_SEPARATORS[token]
        elif token:
            out += _EMAIL_WORDS.get(token.lower()) or _digits(_letters(token))
    return out


def _time(m):
    minutes = int(m[2])
    return _integer(int(m[1])) + "นาฬิกา" + (_integer(minutes) + "นาที" if minutes else "")


def _phone(m):
    return " ".join(_digits(p) for p in re.split("[-.]", m[0]))


def _number(m):
    raw = m[0].lstrip("-")
    whole, dot, part = raw.partition(".")
    if len(whole) < 7:
        return _decimal(m[0])
    return ("ลบ" if m[0][0] == "-" else "") + _digits(whole) + ("จุด" + _digits(part) if dot else "")

# PyThaiNLP keeps these as one word, but ๆ repeats only the last part: ฝนตกหนักๆ -> ฝนตกหนักหนัก.
# "ม" and "บ" are stray dictionary entries: ขนมมาก is split as ขน|มมาก. Listed one by one because
# many similar words are repeated whole or not split at all (แข็งแรง, น้ำหนัก, ผู้ใหญ่).
_REPEAT_TAIL = {
    head + tail: tail
    for tail, heads in {
        "มาก": "ม ดี แย่ คิด พูด คนพูด เรื่อง เมฆ",
        "หนัก": "ตก งาน ทำงาน คิด ป่วย อาการ เน้น เสีย",
        "แรง": "บ ลม มา ไฟ",
        "ดัง": "เสียง",
        "เล็ก": "ตัว ขนาด เด็ก เรื่อง บ้าน เกาะ",
        "ใหญ่": "ขนาด บ้าน งาน เรื่อง ถนน เส้น",
        "ยาว": "หาง",
        "สูง": "ตึก ที่",
        "ต่ำ": "ที่ เสียง",
        "เย็น": "น้ำ ห้อง มือ กาแฟ ชา",
        "ร้อน": "น้ำ ตัว กาแฟ ชา ของ",
        "บาง": "ผม ผิว มีด",
        "ไกล": "ทาง ระยะ แต่",
        "นาน": "ใช้เวลา",
        "น้อย": "พูด ทีละ",
        "สวย": "คน",
        "หวาน": "ขนม ของ น้ำ เสียง",
        "เค็ม": "น้ำ ของ",
        "แก่": "คน",
        "ใหม่": "ตัว สิ่ง เริ่ม",
        "เก่า": "ของ บ้าน เพื่อน",
        "กว้าง": "เปิด",
        "แข็ง": "ของ",
    }.items()
    for head in heads.split()
}


def _repeat(m):
    from pythainlp.tokenize import word_tokenize

    words = [w for w in word_tokenize(m[1], keep_whitespace=False) if re.search(r"\w", w)]
    last = words[-1] if words else m[1]
    return m[1] + _REPEAT_TAIL.get(last, last) * m[3].count("ๆ") + m[2]


def _date(m, d, mo, y):
    return "%d %s %s" % (int(d), _MONTHS[int(mo) - 1], y) if 1 <= int(d) <= 31 and 1 <= int(mo) <= 12 else m[0]


def _dates_and_ranges(s):
    s = re.sub(r"(?<![\d-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d-])", lambda m: _date(m, m[3], m[2], m[1]), s, flags=re.A)
    s = re.sub(
        r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?![\d/])", lambda m: _date(m, m[1], m[2], m[3]), s, flags=re.A
    )
    s = re.sub(r"([฿$€£¥])\s*(\d[\d,]*(?:\.\d+)?)", lambda m: m[2] + " " + _CURRENCY[m[1]], s, flags=re.A)
    s = re.sub(r"(\d)\s*([฿€£¥])", lambda m: m[1] + " " + _CURRENCY[m[2]], s, flags=re.A)
    return re.sub(
        r"(?<![\d-])(\d[\d,]*(?:\.\d+)?%?)\s?[-–]\s?(?=\d[\d,]*(?:\.\d+)?%?(?![\d-]))", r"\1 ถึง ", s, flags=re.A
    )


def normalize(s):
    """Spell out everything that is not a plain word, in Thai."""
    if "ๆ" in s:
        s = _MAIYAMOK.sub(_repeat, s)
    s = re.sub("[๐-๙]", lambda m: _THAI_NUMERAL_MAP[m[0]], s)
    s = _EMAIL.sub(_email, s)
    s = re.sub(r"กม\.?\s?/\s?ชม\.?", "กิโลเมตรต่อชั่วโมง", s)
    s = _ENGLISH.sub(lambda m: _ENGLISH_ABBREVS[m[0].lower()], s)
    s = _UNIT.sub(lambda m: _UNITS[m[1]], s)
    s = _PHONE.sub(_phone, s)
    s = _dates_and_ranges(s)
    # account, parcel and card numbers are read digit by digit
    s = _LONG_CODE.sub(lambda m: m[0].replace("-", " ") if _DATE.fullmatch(m[0]) else _phone(m), s)
    s = _SYMBOL.sub(lambda m: _SYMBOLS[m[0]], s)
    s = _TIME.sub(_time, s)
    s = _ALPHANUM.sub(lambda m: _digits(_letters(m[0])).replace("-", " "), s)
    s = _COMMA_NUMBER.sub(lambda m: _decimal(m[0].replace(",", "")), s)
    s = _NUMBER.sub(_number, s)
    s = _ABBREV.sub(lambda m: _ABBREVIATIONS[m[0]], s)
    return _letters(s).replace("-", " ")


# Codes are read digit by digit (482913 -> 4 8 2 9 1 3), also with words between "code" and the number.
# A number followed by a unit (บาท, นาที, หลัก, ...) is a quantity and stays whole.
_CODE_WORD = r"(?:รหัส(?!ไปรษณีย์)|โค้ด|(?<![A-Za-z])(?:OTP|PIN|passcode|password|code)(?![A-Za-z]))"
_CODE_DIGITS = (
    r"(?<![\d.,])(\d{3,12}|\d{2,4}(?:[ -]\d{2,4}){1,3})(?![\d,]|\.\d|[ -]\d)"
    r"(?!\s*(?:บาท|นาที|วินาที|ชั่วโมง|วัน|เดือน|ปี|ครั้ง|คน|ชิ้น|รายการ|หลัก|ตัว|แต้ม|คะแนน|เปอร์เซ็นต์|%|ดอลลาร์"
    r"|minutes?|seconds?|hours?|days?|digits?|baht))"
)
_CODE_THEN_NUMBER = (
    _re(
        "(" + _CODE_WORD + r"(?:[^\d\n]|\d\s*(?:หลัก|ตัว|digits?)){0,40}?(?:คือ|เป็น|ได้แก่|[:：=]|\bis)\s*[\"“'‘]?)"
        + _CODE_DIGITS,
        re.I,
    ),
    _re(
        "(" + _CODE_WORD + r"(?:\s*(?:OTP|PIN|ผ่าน|ยืนยัน|ตรวจสอบ|เปิดใช้งาน|สินค้า|ส่วนลด|ของ(?:คุณ|ท่าน|ลูกค้า)"
        r"|ที่(?:คุณ|ท่าน)?ได้รับ|นี้|\d\s*(?:หลัก|ตัว)))*\s*[\"“'‘]?)" + _CODE_DIGITS,
        re.I,
    ),
)
_NUMBER_THEN_CODE = _re(
    _CODE_DIGITS + r"(?=\s*(?:คือ|เป็น|is(?:\s+your)?)\s*(?:[A-Za-z]+\s+)?" + _CODE_WORD + ")", re.I
)
_PHONE_SPACES = _re(
    r"((?:โทร(?:ศัพท์)?|เบอร์|ติดต่อ|call|tel)\s*[:.]?\s*)(0\d{1,2})[\s-]?(\d{3})[\s-]?(\d{4})(?!\d)", re.I
)
_ADDRESS = re.compile(
    "รหัสไปรษณีย์|ที่อยู่|ส่งของมาที่|จัดส่ง|จังหวัด|อำเภอ|เขต|แขวง|ตำบล|กรุงเทพ|นคร|เชียง|ภูเก็ต|ขอนแก่น|ชลบุรี|ระยอง|สงขลา"
)


def _spell(s):
    return " ".join(re.sub(r"\D", "", s))


def prepare(s):
    """Rules that need the whole sentence; run before normalize()."""
    s = re.sub("[\u200b-\u200d\ufeff]", "", unicodedata.normalize("NFC", s))
    s = _PHONE_SPACES.sub(r"\1\2-\3-\4", s)
    if _ADDRESS.search(s):  # postcodes
        s = re.sub(r"(?<!\d)(\d{5})(?!\d)", lambda m: " ".join(m[0]), s, flags=re.A)
    if re.search("[\u0e01-\u0e4e]", s):
        s = re.sub(r"\bwww\.", "ดับเบิลยู ดับเบิลยู ดับเบิลยู ดอท ", s, flags=re.A | re.I)
        s = re.sub(r"\.(th|jp|uk|us|io|ai|tv|me)\b", lambda m: m[0].upper(), s, flags=re.A)
        s = re.sub(r"([A-Za-z0-9])\.(?=[A-Za-z]{2,})", r"\1 ดอท ", s)
        s = re.sub(r"([A-Za-z0-9])@(?=[A-Za-z])", r"\1 แอท ", s)
    for pattern in _CODE_THEN_NUMBER:
        s = pattern.sub(lambda m: m[1] + _spell(m[2]), s)
    s = _NUMBER_THEN_CODE.sub(lambda m: _spell(m[1]), s)
    # 14.30 น. is a time, 14.30 บาท is a price
    s = re.sub(r"\b([01]?\d|2[0-3])\.([0-5]\d)(?=\s*(?:น\.|นาฬิกา))", r"\1:\2", s, flags=re.A)
    return re.sub(r"\s+", " ", s).strip()
