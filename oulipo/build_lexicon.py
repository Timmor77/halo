"""Rebuild the French and English word lists in oulipo/data from wordfreq's 200,000 most frequent words.

Words are lowercased, NFC, split on apostrophes and hyphens, and kept only when every character is a Latin
letter. Needs ``wordfreq`` (not in the Halo image), for example
``uv run --no-project --with wordfreq==3.1.1 python -m oulipo.build_lexicon``.
"""

import argparse
import re
import sys
import unicodedata
from pathlib import Path

from wordfreq import top_n_list

from oulipo.lexicon import DATA_DIR, LANGS

TOP_N = 200_000
LETTERS_RE = re.compile(r"^[^\W\d_]+$")


def _is_latin_word(part: str) -> bool:
    return bool(LETTERS_RE.match(part)) and all("LATIN" in unicodedata.name(c, "") for c in part)


def build_words(lang: str) -> list[str]:
    words, seen = [], set()
    for word in top_n_list(lang, TOP_N, wordlist="large"):
        for part in re.split(r"[’'\-]", unicodedata.normalize("NFC", word.lower())):
            if part and part not in seen and _is_latin_word(part):
                seen.add(part)
                words.append(part)
    return words


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DATA_DIR))
    args = parser.parse_args()
    for lang in LANGS:
        words = build_words(lang)
        Path(args.out, f"lexicon_{lang}.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
        sys.stdout.write(f"{lang}: {len(words)} words\n")


if __name__ == "__main__":
    main()
