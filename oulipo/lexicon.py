"""French and English word lists, used to reject invented words, misspellings and the wrong language.

The lists are the most frequent words of `wordfreq` (data under CC BY-SA 4.0, https://github.com/rspeer/wordfreq),
lowercased, NFC, split on apostrophes and hyphens, Latin letters only. ``python -m oulipo.build_lexicon`` rebuilds
them.
"""

from functools import cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
LANGS = ("fr", "en")

# Function words decide the language: each frequent word list holds many words of the other language.
# Several of each lack e, a, i or s, so a lipogram text still shows its language.
FUNCTION_WORDS = {
    "fr": frozenset(
        [
            "le",
            "la",
            "les",
            "l",
            "un",
            "une",
            "des",
            "du",
            "de",
            "d",
            "au",
            "aux",
            "et",
            "ou",
            "où",
            "mais",
            "donc",
            "car",
            "ni",
            "que",
            "qui",
            "quoi",
            "dont",
            "il",
            "ils",
            "elle",
            "elles",
            "on",
            "nous",
            "vous",
            "je",
            "tu",
            "j",
            "se",
            "sa",
            "son",
            "ses",
            "sur",
            "sous",
            "dans",
            "par",
            "pour",
            "sans",
            "avec",
            "vers",
            "chez",
            "plus",
            "moins",
            "très",
            "tout",
            "tous",
            "toute",
            "cela",
            "ça",
            "ce",
            "cet",
            "cette",
            "ces",
            "y",
            "pas",
            "ne",
            "n",
            "mon",
            "ma",
            "mes",
            "ton",
            "ta",
            "nos",
            "vos",
            "leur",
            "leurs",
            "lui",
            "aussi",
            "bien",
            "encore",
            "jamais",
            "toujours",
            "rien",
            "puis",
            "alors",
            "ici",
            "là",
            "quand",
            "comme",
            "si",
            "non",
            "oui",
        ]  # noqa: SIM905
    ),
    "en": frozenset(
        [
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "of",
            "to",
            "in",
            "on",
            "at",
            "by",
            "for",
            "from",
            "with",
            "without",
            "into",
            "onto",
            "upon",
            "over",
            "under",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "it",
            "its",
            "he",
            "his",
            "him",
            "she",
            "her",
            "they",
            "them",
            "their",
            "we",
            "our",
            "you",
            "your",
            "i",
            "my",
            "me",
            "this",
            "that",
            "these",
            "those",
            "not",
            "no",
            "nor",
            "so",
            "as",
            "if",
            "then",
            "than",
            "when",
            "while",
            "who",
            "whom",
            "which",
            "what",
            "all",
            "any",
            "some",
            "very",
            "just",
            "only",
            "also",
        ]  # noqa: SIM905
    ),
}


@cache
def lexicon(lang: str) -> frozenset[str]:
    if lang not in LANGS:
        raise ValueError(f"unknown language {lang!r}; expected one of {LANGS}")
    path = DATA_DIR / f"lexicon_{lang}.txt"
    return frozenset(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def known_ratio(parts: list[str], lang: str) -> float:
    """Share of word parts (two letters or more) found in the language's list; 1.0 when there is none."""
    vocab = lexicon(lang)
    checked = [p.lower() for p in parts if len(p) >= 2]
    if not checked:
        return 1.0
    return sum(p in vocab for p in checked) / len(checked)


def is_language(parts: list[str], lang: str) -> bool:
    """True when the text holds more function words of ``lang`` than of any other language; with none of either
    (a tautogram drops most of them), when its word list knows at least as many words as any other's."""
    lowered = [p.lower() for p in parts]
    counts = {code: sum(p in words for p in lowered) for code, words in FUNCTION_WORDS.items()}
    other = max(count for code, count in counts.items() if code != lang)
    if counts[lang] or other:
        return counts[lang] > other
    return known_ratio(parts, lang) >= max(known_ratio(parts, code) for code in LANGS if code != lang)
