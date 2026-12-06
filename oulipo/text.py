"""Text helpers shared by the checker: Unicode folding, words, lines and the first letter of a line."""

import re
import unicodedata

# Ligatures fold to their letters: "cœur" holds an e, "ægis" an a and an e.
_LIGATURES = {"œ": "oe", "Œ": "oe", "æ": "ae", "Æ": "ae", "ß": "ss"}

# A word for counting: letters, optionally joined by an apostrophe or a hyphen ("l'eau", "peut-être" are one word).
WORD_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")
# A word part: letters only, so elisions and compounds split ("l'eau" -> "l", "eau").
PART_RE = re.compile(r"[^\W\d_]+")
# What may precede the first letter of a line: markdown, bullets, numbering, quotes, spaces.
_LINE_PREFIX_RE = re.compile(r"^[\s>*_#~`\-–—•·.)(\[\]\"«»“”‘’'0-9:]+")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def fold_char(char: str) -> str:
    """The lowercase base letter(s) of a character: "É" -> "e", "œ" -> "oe", "ç" -> "c"."""
    if char in _LIGATURES:
        return _LIGATURES[char]
    decomposed = unicodedata.normalize("NFD", char)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def fold(text: str) -> str:
    return "".join(fold_char(c) for c in text)


def is_latin_letter(char: str) -> bool:
    return char.isalpha() and "LATIN" in unicodedata.name(char, "")


def non_latin_letters(text: str) -> list[str]:
    """Letters from another script, e.g. a Cyrillic "е" standing in for a Latin "e"."""
    return sorted({c for c in nfc(text) if c.isalpha() and not is_latin_letter(c)})


def words(text: str) -> list[str]:
    return WORD_RE.findall(nfc(text))


def word_parts(text: str) -> list[str]:
    return PART_RE.findall(nfc(text))


def lines(text: str) -> list[str]:
    return [line.strip() for line in nfc(text).splitlines() if line.strip()]


def first_letter(line: str) -> str:
    """The folded first letter of a line, past any markdown or bullet; "" when the line has no letter."""
    stripped = _LINE_PREFIX_RE.sub("", line)
    for char in stripped:
        if char.isalpha():
            return fold_char(char)[:1]
    return ""
