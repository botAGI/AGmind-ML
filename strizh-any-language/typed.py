#!/usr/bin/env python3
"""How people really type: Armenian and Georgian in Latin letters, Kazakh on a Russian keyboard, Uzbek in the other alphabet.

typed(lang, text)        one fixed spelling, used in the tests
typed(lang, text, rng)   a random spelling out of the usual ones, used in training
back(lang, text)         the same text turned back by a simple rule (no rule exists for Kazakh: the letters are lost)

  python typed.py hy "Որտե՞ղ է գտնվում Մատենադարանը"

A language without a table comes back unchanged. To add one: a dictionary letter → usual spellings, the most usual first, and a line in TABLES.
"""
import re

APO = "ʻʼ‘’'`´"
V = "aeiouўo"
UZ = {"sh": "ш", "ch": "ч", "yo": "ё", "yu": "ю", "ya": "я", "ye": "е", "a": "а", "b": "б", "d": "д", "f": "ф", "g": "г", "h": "ҳ", "i": "и", "j": "ж", "k": "к", "l": "л",
      "m": "м", "n": "н", "o": "о", "p": "п", "q": "қ", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в", "x": "х", "y": "й", "z": "з", "c": "к", "w": "в"}
UZ_BACK = {"ш": "sh", "ч": "ch", "ё": "yo", "ю": "yu", "я": "ya", "а": "a", "б": "b", "д": "d", "ф": "f", "г": "g", "ҳ": "h", "и": "i", "ж": "j", "к": "k", "л": "l", "м": "m",
           "н": "n", "о": "o", "п": "p", "қ": "q", "р": "r", "с": "s", "т": "t", "у": "u", "в": "v", "х": "x", "й": "y", "з": "z", "ў": "oʻ", "ғ": "gʻ", "ъ": "ʼ", "э": "e", "ц": "ts", "ы": "i", "ь": "", "щ": "sh"}
# the first spelling of a letter is the one the tests use
KA = {k: v.split("|") for k, v in zip("აბგდევზთიკლმნოპჟრსტუფქღყშჩცძწჭხჯჰ",
      "a b g d e v z t|t|th i k l m n o p zh|j r s t u p|f|ph k|q gh|g q|y sh ch ts|c dz|z ts|w|c ch|tch kh|x|h j h".split())}
HY = {k: v.split("|") for k, v in zip("աբգդեզէըթժիլխծկհձղճմյնշոչպջռսվտրցւփքօֆև",
      "a b g d e z e y|e|@|i t|th zh|j i l kh|x ts|c k h dz|z gh|x ch|j|tch m y n sh o ch p j r|rr s v t r ts|c v p|ph k|q o f ev".split())}
KK = {k: v.split("|") for k, v in zip("әғқңөұүһі", "а|э|а г к н о|о|у у у х и|ы|и".split())}
TABLES = {"hy": HY, "ka": KA, "kk": KK}  # Uzbek has two alphabets with rules of their own, see below
MARKS = {"։": ".", "՞": "", "՛": "", "՜": "", "՝": ","}


def case(src, dst):
    return dst.upper() if len(src) == 1 and src.isupper() and len(dst) == 1 else dst.capitalize() if src[:1].isupper() else dst


def letters(t, table, rng=None):
    """Every letter by the table; one writer keeps to one spelling through the whole text."""
    pick = {k: v[0] if rng is None else rng.choice(v) for k, v in table.items()}
    if table is HY:
        t = t.replace("ու", "u").replace("Ու", "U").replace("ՈՒ", "U")
        if rng is not None and rng.random() < 0.5:  # many write the sound at the start of a word
            t = re.sub(r"\bո(?=[ա-և])", "vo", re.sub(r"\bե(?=[ա-և])", "ye", t))
    return "".join(case(c, pick[c.lower()]) if c.lower() in pick else MARKS.get(c, c) for c in t)


def uz_cyrillic(t):
    t = re.sub(f"([oO])[{APO}]", lambda m: "Ў" if m[1] == "O" else "ў", t)
    t = re.sub(f"([gG])[{APO}]", lambda m: "Ғ" if m[1] == "G" else "ғ", t)
    out, i = [], 0
    while i < len(t):
        two, one = t[i:i + 2], t[i]
        prev = t[i - 1].lower() if i else " "
        if two.lower() in UZ and len(two) == 2:
            out.append(case(two, UZ[two.lower()])); i += 2; continue
        if one.lower() == "e":
            out.append(case(one, "э" if not prev.isalpha() or prev in V else "е"))
        elif one in APO and prev.isalpha():
            out.append("ъ")
        else:
            out.append(case(one, UZ[one.lower()]) if one.lower() in UZ else one)
        i += 1
    return "".join(out)


def uz_latin(t):
    out = []
    for i, c in enumerate(t):
        prev = t[i - 1].lower() if i else " "
        x = c.lower()
        if x == "е":
            out.append(case(c, "ye" if not prev.isalpha() or prev in "аеёиоуўэюяъ" else "e"))
        else:
            out.append(case(c, UZ_BACK[x]) if x in UZ_BACK else c)
    return "".join(out)


def typed(lang, t, rng=None):
    if lang in TABLES:
        return letters(t, TABLES[lang], rng)
    if lang != "uz":
        return t
    if rng is not None and rng.random() < 0.4:  # Latin letters without the apostrophes
        return re.sub(f"[{APO}]", "", t)
    return uz_cyrillic(t)


HY_BACK = {"sh": "շ", "ch": "չ", "kh": "խ", "gh": "ղ", "zh": "ժ", "dz": "ձ", "ts": "ց", "ev": "և", "u": "ու", "a": "ա", "b": "բ", "g": "գ", "d": "դ", "e": "ե", "z": "զ", "t": "տ", "i": "ի", "l": "լ",
           "k": "կ", "h": "հ", "m": "մ", "y": "յ", "n": "ն", "o": "ո", "p": "պ", "j": "ջ", "r": "ր", "s": "ս", "v": "վ", "f": "ֆ", "x": "խ", "q": "ք", "c": "ց"}
KA_BACK = {"sh": "შ", "ch": "ჩ", "kh": "ხ", "gh": "ღ", "zh": "ჟ", "dz": "ძ", "ts": "ც", "a": "ა", "b": "ბ", "g": "გ", "d": "დ", "e": "ე", "v": "ვ", "z": "ზ", "t": "თ", "i": "ი", "l": "ლ", "k": "კ",
           "m": "მ", "n": "ნ", "o": "ო", "p": "პ", "r": "რ", "s": "ს", "u": "უ", "q": "ყ", "j": "ჯ", "h": "ჰ", "x": "ხ", "c": "ც", "w": "წ", "f": "ფ", "y": "ყ"}


def back(lang, t):
    if lang == "uz":
        return uz_latin(t)
    if lang not in ("hy", "ka"):
        return None
    keep = re.split(r"(\b[A-Z][A-Z0-9]+\b)", t)  # DVD and other abbreviations stay
    if len(keep) > 1:
        return "".join(w if k % 2 else back(lang, w) for k, w in enumerate(keep))
    table, out, i, low = {"hy": HY_BACK, "ka": KA_BACK}[lang], [], 0, t.lower()
    while i < len(low):
        two, one = low[i:i + 2], low[i]
        prev, nxt = low[i - 1] if i else " ", low[i + 1] if i + 1 < len(low) else " "
        if two in table and len(two) == 2:
            out.append(table[two]); i += 2; continue
        if lang == "hy" and one == "y" and nxt not in "aeiou" and prev not in "aeiou":
            out.append("ը")
        elif lang == "hy" and one == "e" and not prev.isalpha():
            out.append("է")
        else:
            out.append(table.get(one, t[i]))
        i += 1
    return "".join(out)


if __name__ == "__main__":
    import random
    import sys
    lang, text = sys.argv[1], " ".join(sys.argv[2:])
    print("test: ", typed(lang, text))
    for i in range(3):
        print("train:", typed(lang, text, random.Random(i)))
    print("back: ", back(lang, typed(lang, text)))
