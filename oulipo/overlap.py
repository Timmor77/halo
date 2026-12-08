"""Audit what the eval shares with training: topics, acrostic words and request wordings.

Eval topics come from their own list, so the check is for near-duplicates: an eval topic sharing a content word with
a training topic of its language (the two eval lists translate each other, so this also catches a theme trained in
the other language). Acrostic words are compared across both languages, and the robustness eval's held-out
wordings against the training wordings. ``python -m oulipo.overlap --n 400 --seeds 0 1 2`` prints the report.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from oulipo.phrasing import HELD_OUT, TRAIN, Wording
from oulipo.tasks import acrostic_pool, build_tasks, topic_pool
from oulipo.text import fold

LANGS = ("fr", "en")
# Function words ignored when two topics are compared.
STOPWORDS = {
    "fr": {"la", "le", "les", "un", "une", "des", "de", "du", "en", "au", "aux", "sous", "sur", "après", "qui", "et"},
    "en": {"the", "a", "an", "in", "at", "of", "on", "after", "under", "and", "to", "with", "by", "that"},
}
_WORD_RE = re.compile(r"[^\W\d_]+")


def content_words(topic: str, lang: str) -> set[str]:
    """Lowercased, accent-folded words of three letters or more, minus function words, with a final s dropped."""
    found = set()
    for word in _WORD_RE.findall(topic.lower()):
        if word in STOPWORDS[lang] or len(word) < 3:
            continue
        word = fold(word)
        found.add(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return found


def _templates(wording: Wording) -> set[str]:
    found = {t for lang in LANGS for t in wording.heads[lang] + wording.intros[lang]}
    return found | {t for lang in LANGS for phrasings in wording.rules[lang].values() for t in phrasings}


def audit(n: int, seeds: list[int]) -> dict:
    train_topics = {lang: topic_pool(lang, "train") for lang in LANGS}
    eval_topics = {lang: topic_pool(lang, "eval") for lang in LANGS}
    near = []  # (language, eval topic, training topic, shared words)
    for lang in LANGS:
        for topic in eval_topics[lang]:
            for other in train_topics[lang]:
                common = content_words(topic, lang) & content_words(other, lang)
                if topic == other or common:
                    near.append((lang, topic, other, sorted(common)))

    trained_words = {fold(w) for lang in LANGS for w in acrostic_pool(lang, "train")}
    shared_words = [(lang, w) for lang in LANGS for w in acrostic_pool(lang, "eval") if fold(w) in trained_words]
    shared_wordings = sorted(_templates(HELD_OUT) & _templates(TRAIN))

    near_set = {(lang, topic) for lang, topic, _, _ in near}
    counts = {"tasks": 0, "near_duplicate_topic": 0, "shared_acrostic_word": 0}
    for seed in seeds:
        for task in build_tasks("eval", n, seed):
            acrostic = next((c["word"] for c in task["constraints"] if c["kind"] == "acrostic"), None)
            counts["tasks"] += 1
            counts["near_duplicate_topic"] += (task["lang"], task["topic"]) in near_set
            counts["shared_acrostic_word"] += acrostic is not None and fold(acrostic) in trained_words
    return {
        "topics": {lang: {"train": len(train_topics[lang]), "eval": len(eval_topics[lang])} for lang in LANGS},
        "near_duplicate_topics": near,
        "shared_acrostic_words": shared_words,
        "shared_wordings": shared_wordings,
        "eval_tasks": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, help="JSON report")
    args = parser.parse_args()
    result = audit(args.n, args.seeds)
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write = sys.stdout.write
    write(f"topics per language: {result['topics']}\n")
    write(f"eval topics sharing a content word with a training topic ({len(result['near_duplicate_topics'])}):\n")
    for lang, topic, other, common in result["near_duplicate_topics"]:
        write(f"  {lang} eval {topic!r} ~ training {other!r} {common}\n")
    write(f"eval acrostic words trained on in either language: {result['shared_acrostic_words']}\n")
    write(f"wordings shared by the training and held-out tables: {result['shared_wordings']}\n")
    write(f"eval tasks flagged: {json.dumps(result['eval_tasks'])}\n")


if __name__ == "__main__":
    main()
