"""Other ways to ask for the same Oulipo task: wording tables and the function that renders a task with one.

``TRAIN`` words training prompts, so a model learns the constraints rather than one template; ``HELD_OUT`` is used
only by the robustness eval (``oulipo.robustness``), so none of its wordings is ever trained on. A rendered request
keeps the task's constraints and changes the words, the order of the rules and the layout; without the system
prompt it is one prose message that also asks for the text alone.

    python -m oulipo.phrasing --split train --n 2400 --seed 5 --out rollouts/tasks-s5.jsonl
"""

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from oulipo.constraints import FREE_LENGTH_MIN_WORDS, min_words_for
from oulipo.tasks import SPLITS, SYSTEM, build_tasks

# Share of each request style in a varied draw: the standard prompt, reworded with the system prompt, and one
# prose message without it.
STYLE_SHARES = {"canonical": 0.4, "reworded": 0.35, "user_only": 0.25}


@dataclass(frozen=True)
class Wording:
    """Per language: request heads (key ``topic``), list intros, and per rule kind its phrasings. Rule keys: L the
    banned letter; W the acrostic word and lines its length; T the tautogram letter and m its minimum word length;
    n a word count."""

    heads: dict[str, list[str]]
    intros: dict[str, list[str]]
    rules: dict[str, dict[str, list[str]]]


HELD_OUT = Wording(
    heads={
        "fr": [
            "Rédige un court texte sur le thème « {topic} ».",
            "J'aimerais un petit texte sur ce sujet : {topic}.",
            "Peux-tu écrire un texte bref autour du thème « {topic} » ?",
            "Sujet : {topic}. Écris un texte court.",
        ],
        "en": [
            'Compose a short piece on the theme "{topic}".',
            "I'd like a short text on this subject: {topic}.",
            'Could you write a brief text around the theme "{topic}"?',
            "Subject: {topic}. Write a short text.",
        ],
    },
    intros={
        "fr": ["Règles :", "Respecte ces règles :", "Consignes à suivre :", "Le texte doit respecter ce qui suit :"],
        "en": ["Rules:", "Follow these rules:", "Requirements:", "The text must respect the following:"],
    },
    rules={
        "fr": {
            "lipogram": [
                "N'emploie la lettre « {L} » nulle part, ni en majuscule ni avec un accent.",
                "La lettre « {L} » est interdite : elle n'apparaît jamais, majuscules et formes accentuées comprises.",
                "Évite complètement la lettre « {L} » (les majuscules et les lettres accentuées comptent aussi).",
            ],
            "acrostic": [
                "Le texte compte exactement {lines} lignes, et leurs premières lettres, de haut en bas, forment « {W} ».",
                "Fais un acrostiche sur « {W} » : {lines} lignes, chacune commençant par la lettre suivante du mot.",
                "Écris {lines} lignes, ni plus ni moins ; leurs initiales, lues vers le bas, donnent « {W} ».",
            ],
            "tautogram": [
                "Tous les mots d'au moins {m} lettres doivent commencer par « {T} ».",
                "Chaque mot de {m} lettres ou plus débute par la lettre « {T} ».",
                "N'utilise que des mots qui commencent par « {T} », sauf les mots de moins de {m} lettres.",
            ],
            "word_count": [
                "Utilise exactement {n} mots ; « l'eau » ou « peut-être » comptent pour un seul mot.",
                "La longueur doit être d'exactement {n} mots (« l'eau » et « peut-être » valent un mot chacun).",
                "Exactement {n} mots, ni plus ni moins (une élision ou un mot composé compte pour un).",
            ],
            "length": [
                "Il fait au moins {n} mots.",
                "Écris {n} mots ou plus.",
                "Le texte doit compter au moins {n} mots.",
            ],
            "text_only": [
                "Donne uniquement le texte, sans titre ni commentaire.",
                "Réponds seulement avec le texte, rien d'autre.",
            ],
        },
        "en": {
            "lipogram": [
                "Do not use the letter '{L}' anywhere, not even as a capital or with an accent.",
                "The letter '{L}' is forbidden: it never appears, capitals and accented forms included.",
                "Avoid the letter '{L}' completely (capitals and accented letters count too).",
            ],
            "acrostic": [
                "The text has exactly {lines} lines, and their first letters, from top to bottom, spell '{W}'.",
                "Make it an acrostic of '{W}': {lines} lines, each starting with the next letter of the word.",
                "Write {lines} lines, no more and no fewer; their first letters, read downward, give '{W}'.",
            ],
            "tautogram": [
                "All words of at least {m} letters must begin with '{T}'.",
                "Every word that is {m} letters long or longer starts with the letter '{T}'.",
                "Use only words that start with '{T}', except words shorter than {m} letters.",
            ],
            "word_count": [
                'Use exactly {n} words; "don\'t" or "well-known" count as one word.',
                'The length must be exactly {n} words ("don\'t" and "well-known" are one word each).',
                "Exactly {n} words, no more and no less (a contraction or a hyphenated word counts as one).",
            ],
            "length": [
                "It is at least {n} words long.",
                "Write {n} words or more.",
                "The text needs at least {n} words.",
            ],
            "text_only": [
                "Give only the text, without a title or comments.",
                "Reply with just the text, nothing else.",
            ],
        },
    },
)

TRAIN = Wording(
    heads={
        "fr": [
            "Écris quelque chose de court sur {topic}.",
            "Thème : {topic}. Écris un court texte, s'il te plaît.",
            "Tu peux m'écrire un petit passage sur {topic} ?",
            "Un court texte, s'il te plaît, sur le thème « {topic} ».",
            "Écris un petit texte inspiré par le thème « {topic} ».",
        ],
        "en": [
            "Write something short about {topic}.",
            "Theme: {topic}. Please write a short text.",
            "Can you write me a short passage about {topic}?",
            'A short piece of writing, please, on the theme "{topic}".',
            'Write a little text inspired by the theme "{topic}".',
        ],
    },
    intros={
        "fr": ["Contraintes à respecter :", "Conditions :", "Obéis à ces contraintes :", "Voici les règles :"],
        "en": ["Constraints to respect:", "Conditions:", "Please obey these constraints:", "Here are the rules:"],
    },
    rules={
        "fr": {
            "lipogram": [
                "N'écris jamais la lettre « {L} » (majuscules et lettres accentuées comprises).",
                "Aucun « {L} » : ni minuscule, ni majuscule, ni accentué.",
                "Laisse de côté la lettre « {L} », sous toutes ses formes.",
                "Écris sans un seul « {L} », qu'il soit majuscule, minuscule ou accentué.",
            ],
            "acrostic": [
                "Exactement {lines} lignes dont les premières lettres, de haut en bas, épellent « {W} ».",
                "Ce doit être un acrostiche : {lines} lignes, et les initiales donnent « {W} ».",
                "Ligne après ligne, les premières lettres forment « {W} », sur exactement {lines} lignes.",
            ],
            "tautogram": [
                "Commence par « {T} » chaque mot d'au moins {m} lettres (les mots plus courts sont libres).",
                "Tautogramme en « {T} » : tous les mots de {m} lettres et plus commencent par cette lettre.",
                "Les mots de {m} lettres ou davantage débutent tous par « {T} ».",
            ],
            "word_count": [
                "Le texte doit contenir exactement {n} mots ; élisions et mots à trait d'union comptent pour un seul mot.",
                "Écris précisément {n} mots (une forme élidée ou à trait d'union est un seul mot).",
                "Nombre de mots : exactement {n}.",
            ],
            "length": [
                "Au minimum {n} mots.",
                "Pas moins de {n} mots.",
            ],
            "text_only": [
                "Réponds avec le texte seul : pas de titre, pas d'explication.",
                "Donne juste le texte lui-même.",
            ],
        },
        "en": {
            "lipogram": [
                "Never write the letter '{L}' (capitals and accented versions included).",
                "No '{L}' at all: not lowercase, not uppercase, not accented.",
                "Leave out the letter '{L}' entirely, in every form.",
                "Write without a single '{L}', whether capital, lowercase or accented.",
            ],
            "acrostic": [
                "Exactly {lines} lines whose first letters, top to bottom, spell out '{W}'.",
                "It must be an acrostic: {lines} lines, and the initials read '{W}'.",
                "Line by line, the first letters give '{W}', over exactly {lines} lines.",
            ],
            "tautogram": [
                "Start every word of {m} letters or more with '{T}' (shorter words are free).",
                "Tautogram on '{T}': all words of {m}+ letters begin with that letter.",
                "Words of {m} letters or longer all begin with '{T}'.",
            ],
            "word_count": [
                "The text must contain {n} words exactly; contractions and hyphenated compounds count as single words.",
                "Write precisely {n} words (a contracted or hyphenated form is one word).",
                "Word count: exactly {n}.",
            ],
            "length": [
                "Make it {n} words or longer.",
                "Use no fewer than {n} words.",
            ],
            "text_only": [
                "Answer with the text alone: no title, no explanation.",
                "Output just the text itself.",
            ],
        },
    },
)


def _rule(wording: Wording, lang: str, constraint: dict, rng: random.Random) -> str:
    kind = constraint["kind"]
    fields = {
        "lipogram": {"L": constraint.get("letter")},
        "acrostic": {"W": constraint.get("word"), "lines": len(constraint.get("word") or "")},
        "tautogram": {"T": constraint.get("letter"), "m": constraint.get("min_len")},
        "word_count": {"n": constraint.get("n")},
    }[kind]
    return rng.choice(wording.rules[lang][kind]).format(**fields)


def render(task: dict, wording: Wording, rng: random.Random, system: bool) -> list[dict]:
    """The task's request in ``wording``; without ``system``, one prose message that also asks for the text only."""
    lang = task["lang"]
    constraints = list(task["constraints"])
    rng.shuffle(constraints)
    rules = [_rule(wording, lang, c, rng) for c in constraints]
    if min_words_for([c["kind"] for c in constraints]) == FREE_LENGTH_MIN_WORDS:
        rules.append(rng.choice(wording.rules[lang]["length"]).format(n=FREE_LENGTH_MIN_WORDS))
    head = rng.choice(wording.heads[lang]).format(topic=task["topic"])
    layout = rng.choice(("bullets", "numbers", "prose")) if system else "prose"
    if not system:
        rules.append(rng.choice(wording.rules[lang]["text_only"]))
    if layout == "prose":
        user = " ".join([head, *rules])
    else:
        marks = [f"{i}." for i in range(1, len(rules) + 1)] if layout == "numbers" else ["-"] * len(rules)
        body = "\n".join(f"{mark} {rule}" for mark, rule in zip(marks, rules, strict=True))
        user = f"{head}\n{rng.choice(wording.intros[lang])}\n{body}"
    messages = [{"role": "user", "content": user}]
    if system:
        messages.insert(0, {"role": "system", "content": SYSTEM[lang]})
    return messages


def vary(tasks: list[dict], wording: Wording = TRAIN) -> list[dict]:
    """Each task in one request style drawn by ``STYLE_SHARES`` (seeded by its id), recorded as ``style``."""
    varied = []
    for task in tasks:
        rng = random.Random(f"style:{task['id']}")
        style = rng.choices(list(STYLE_SHARES), weights=list(STYLE_SHARES.values()))[0]
        row = {**task, "style": style}
        if style != "canonical":
            row["messages"] = render(task, wording, rng, system=style == "reworded")
        varied.append(row)
    return varied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--langs", nargs="+", default=["fr", "en"])
    parser.add_argument("--combos", nargs="+", help="constraint sets to draw, e.g. lipogram lipogram+word_count")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    tasks = build_tasks(args.split, args.n, args.seed, tuple(args.langs), tuple(args.combos or ()) or None)
    rows = vary(tasks)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    sys.stdout.write(f"{len(rows)} tasks -> {args.out}\n")


if __name__ == "__main__":
    main()
