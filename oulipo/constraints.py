"""Oulipo constraints and the guards every answer must pass, each checked exactly by code.

A constraint describes itself in French or English (the prompt) and checks a text: ``ok`` for an exact pass and
``score`` in [0, 1] for partial credit. Guards reject texts that satisfy a constraint by cheating: letters from
another script, invented or misspelled words, the wrong language, a text too short or made of repetitions.
"""

from dataclasses import asdict, dataclass

from oulipo.lexicon import is_language, known_ratio
from oulipo.text import first_letter, fold, fold_char, lines, non_latin_letters, word_parts, words

MIN_WORDS = 8
# Without a word count or an acrostic the prompt asks for 30 words or more: a three-word lipogram is no text.
FREE_LENGTH_MIN_WORDS = 30
MAX_WORDS = 300
MIN_KNOWN_RATIO = 0.9
MIN_DISTINCT_RATIO = 0.4
MIN_LINE_WORDS = 2  # an acrostic line is a line of text, not a lone letter


@dataclass(frozen=True)
class Check:
    ok: bool
    score: float
    detail: str


@dataclass(frozen=True)
class Lipogram:
    """The text never uses ``letter``, accented forms and ligatures included ("é" and "œ" hold an e)."""

    letter: str
    kind: str = "lipogram"

    def describe(self, lang: str) -> str:
        if lang == "fr":
            return f"N'utilise jamais la lettre « {self.letter} », sous aucune forme (ni accentuée, ni majuscule)."
        return f"Never use the letter '{self.letter}', in any form (uppercase or accented)."

    def check(self, text: str) -> Check:
        count = fold(text).count(self.letter)
        return Check(count == 0, 1.0 / (1 + count), f"{count} × '{self.letter}'")


@dataclass(frozen=True)
class Acrostic:
    """Exactly ``len(word)`` lines of two words or more, whose first letters spell ``word`` top to bottom."""

    word: str
    kind: str = "acrostic"

    def describe(self, lang: str) -> str:
        n = len(self.word)
        if lang == "fr":
            return (
                f"Écris exactement {n} lignes ; la première lettre de chaque ligne, lue de haut en bas, "
                f"forme le mot « {self.word} »."
            )
        return f"Write exactly {n} lines; the first letter of each line, read top to bottom, spells '{self.word}'."

    def check(self, text: str) -> Check:
        target = fold(self.word)
        text_lines = lines(text)
        initials = "".join(first_letter(line) for line in text_lines)
        matched = sum(a == b for a, b in zip(initials, target, strict=False))
        length_factor = min(len(initials), len(target)) / max(len(initials), len(target), 1)
        stubs = sum(len(words(line)) < MIN_LINE_WORDS for line in text_lines)
        score = matched / len(target) * length_factor * (1 - stubs / max(len(text_lines), 1))
        detail = f"initials {initials.upper() or '∅'} for {target.upper()}" + (
            f", {stubs} stub lines" if stubs else ""
        )
        return Check(initials == target and not stubs, score, detail)


@dataclass(frozen=True)
class Tautogram:
    """Every word of ``min_len`` letters or more starts with ``letter`` (elisions and compounds split)."""

    letter: str
    min_len: int = 3
    kind: str = "tautogram"

    def describe(self, lang: str) -> str:
        if lang == "fr":
            return f"Chaque mot de {self.min_len} lettres ou plus commence par la lettre « {self.letter} »."
        return f"Every word of {self.min_len} letters or more starts with the letter '{self.letter}'."

    def check(self, text: str) -> Check:
        long_parts = [p for p in word_parts(text) if len(p) >= self.min_len]
        if not long_parts:
            return Check(False, 0.0, "no word long enough")
        hits = sum(fold_char(p[0])[:1] == self.letter for p in long_parts)
        return Check(hits == len(long_parts), hits / len(long_parts), f"{hits}/{len(long_parts)} words")


@dataclass(frozen=True)
class WordCount:
    """Exactly ``n`` words; "l'eau" and "peut-être" count as one word each."""

    n: int
    kind: str = "word_count"

    def describe(self, lang: str) -> str:
        if lang == "fr":
            return f"Le texte contient exactement {self.n} mots (« l'eau » ou « peut-être » comptent pour un mot)."
        return f'The text has exactly {self.n} words ("don\'t" or "well-known" count as one word).'

    def check(self, text: str) -> Check:
        count = len(words(text))
        return Check(count == self.n, max(0.0, 1.0 - abs(count - self.n) / self.n), f"{count}/{self.n} words")


@dataclass(frozen=True)
class BannedWords:
    """None of ``banned`` appears, nor any word that starts with one ("parfait" bans "parfaite", "parfaitement")."""

    banned: tuple[str, ...]
    kind: str = "banned_words"

    def __post_init__(self) -> None:
        object.__setattr__(self, "banned", tuple(fold(w) for w in self.banned))

    def describe(self, lang: str) -> str:
        listed = ", ".join(f"« {w} »" if lang == "fr" else f"'{w}'" for w in self.banned)
        if lang == "fr":
            return f"N'utilise aucun de ces mots, ni leurs dérivés : {listed}."
        return f"Use none of these words, nor words built on them: {listed}."

    def check(self, text: str) -> Check:
        hits = [part for part in (fold(w) for w in words(text)) if part.startswith(self.banned)]
        return Check(
            not hits, 1.0 / (1 + len(hits)), f"{len(hits)} banned" + (f": {', '.join(hits[:3])}" if hits else "")
        )


Constraint = Lipogram | Acrostic | Tautogram | WordCount | BannedWords
CONSTRAINT_TYPES: dict[str, type] = {cls.kind: cls for cls in (Lipogram, Acrostic, Tautogram, WordCount, BannedWords)}


def constraint_from_dict(data: dict) -> Constraint:
    fields = {k: v for k, v in data.items() if k != "kind"}
    return CONSTRAINT_TYPES[data["kind"]](**fields)


def constraint_to_dict(constraint: Constraint) -> dict:
    return asdict(constraint)


def min_words_for(kinds: list[str]) -> int:
    """The length floor of a task: its word count or acrostic sets the length, otherwise the prompt's 30 words."""
    return MIN_WORDS if {"word_count", "acrostic"} & set(kinds) else FREE_LENGTH_MIN_WORDS


def guard_failure(text: str, lang: str, min_words: int = MIN_WORDS) -> str | None:
    """The first guard the text fails, or None: script, length, language, lexicon, repetition."""
    foreign = non_latin_letters(text)
    if foreign:
        return f"script: {''.join(foreign)}"
    count = len(words(text))
    if count < min_words:
        return f"too_short: {count} words"
    if count > MAX_WORDS:
        return f"too_long: {count} words"
    parts = word_parts(text)
    if not is_language(parts, lang):
        return f"language: not {lang}"
    ratio = known_ratio(parts, lang)
    if ratio < MIN_KNOWN_RATIO:
        return f"lexicon: {ratio:.2f} known"
    long_parts = [p.lower() for p in parts if len(p) >= 3]
    if len(long_parts) >= 20 and len(set(long_parts)) / len(long_parts) < MIN_DISTINCT_RATIO:
        return "repetitive"
    return None
