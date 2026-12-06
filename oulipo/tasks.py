"""Seeded generator of Oulipo writing tasks in French and English, with disjoint train and eval pools.

A task is a topic plus one to three constraints. Topics and acrostic words are split between ``train`` and
``eval`` by a stable hash, so eval items never reuse a training topic or word; ``eval`` also draws combinations of
three constraints, which training never sees. ``python -m oulipo.tasks --split eval --n 300 --seed 0`` prints JSONL.
"""

import argparse
import hashlib
import json
import random
import sys

from oulipo.constraints import (
    FREE_LENGTH_MIN_WORDS,
    Acrostic,
    Constraint,
    Lipogram,
    Tautogram,
    WordCount,
    constraint_to_dict,
    min_words_for,
)

SPLITS = ("train", "eval")
EVAL_SHARE = 0.25

TOPICS = {
    "fr": [
        "la mer en hiver",
        "un chat qui dort",
        "Paris la nuit",
        "le désert",
        "une forêt après la pluie",
        "un marché le matin",
        "la lune",
        "un vieux phare",
        "le premier jour d'école",
        "une bibliothèque",
        "le café du coin",
        "un orage d'été",
        "la montagne",
        "un train de nuit",
        "un jardin potager",
        "une ville sous la neige",
        "le vent",
        "un musée vide",
        "une fête de village",
        "le silence",
        "un pêcheur",
        "la cuisine de grand-mère",
        "un voyage en bateau",
        "une horloge",
        "un pont",
        "la rentrée",
        "un concert",
        "une lettre d'amour",
        "le printemps",
        "un chien perdu",
        "une île",
        "le métro",
        "les étoiles",
        "un boulanger",
        "la plage au matin",
        "un livre ancien",
        "le brouillard",
        "un vélo",
        "une rivière",
        "un dimanche",
        "le marché aux fleurs",
        "une tempête",
        "la nuit blanche",
        "un rêve",
        "une cabane",
        "un oiseau",
        "la gare",
        "le soleil couchant",
        "une partie d'échecs",
        "un nuage",
        "le port",
        "une danse",
        "un mur de pierre",
        "la pluie",
        "un champ de blé",
        "une bougie",
        "le carnaval",
        "un violon",
        "une course",
        "le jardin public",
    ],
    "en": [
        "the sea in winter",
        "a sleeping cat",
        "a city at night",
        "the desert",
        "a forest after rain",
        "a morning market",
        "the moon",
        "an old lighthouse",
        "the first day of school",
        "a library",
        "a corner cafe",
        "a summer storm",
        "the mountains",
        "a night train",
        "a vegetable garden",
        "a town under snow",
        "the wind",
        "an empty museum",
        "a village fair",
        "silence",
        "a fisherman",
        "grandmother's kitchen",
        "a boat trip",
        "a clock",
        "a bridge",
        "autumn",
        "a concert",
        "a love letter",
        "spring",
        "a lost dog",
        "an island",
        "the subway",
        "the stars",
        "a baker",
        "the beach at dawn",
        "an old book",
        "fog",
        "a bicycle",
        "a river",
        "a Sunday",
        "a flower market",
        "a storm",
        "a sleepless night",
        "a dream",
        "a cabin",
        "a bird",
        "a train station",
        "the sunset",
        "a game of chess",
        "a cloud",
        "the harbour",
        "a dance",
        "a stone wall",
        "rain",
        "a wheat field",
        "a candle",
        "a carnival",
        "a violin",
        "a race",
        "the park",
    ],
}

ACROSTIC_WORDS = {
    "fr": [
        "MER",
        "SOL",
        "AMI",
        "ART",
        "NUIT",
        "LUNE",
        "CHAT",
        "PAIN",
        "ROSE",
        "VENT",
        "BOIS",
        "PORT",
        "FLEUR",
        "ROUTE",
        "TEMPS",
        "MONDE",
        "ARBRE",
        "PLUIE",
        "SABLE",
        "SOLEIL",
        "JARDIN",
        "ORAGE",
        "MUSIQUE",
        "VOYAGE",
        "CANAL",
        "FORET",
        "NUAGE",
        "LIVRE",
        "OMBRE",
        "SAISON",
        "ETOILE",
        "RIVAGE",
    ],
    "en": [
        "SEA",
        "SUN",
        "OAK",
        "ART",
        "MOON",
        "RAIN",
        "STAR",
        "BIRD",
        "WIND",
        "ROAD",
        "TREE",
        "SNOW",
        "OCEAN",
        "STORM",
        "CLOUD",
        "RIVER",
        "LIGHT",
        "NIGHT",
        "BREAD",
        "STONE",
        "GARDEN",
        "TRAVEL",
        "WINTER",
        "SPRING",
        "SILVER",
        "CANDLE",
        "ISLAND",
        "HARBOR",
        "FOREST",
        "SHADOW",
        "MUSIC",
        "DREAM",
    ],
}

# Lipogram letters, the most frequent first; tautogram letters that start many common words.
LIPOGRAM_LETTERS = {"fr": "eaisnrtoul", "en": "eatoinsrhl"}
TAUTOGRAM_LETTERS = {"fr": "pcmdsbltfv", "en": "sctpbmfdlwh"}

# Constraint sets per split: training sees one or two constraints, eval adds held-out triples.
TRAIN_COMBOS = [
    ("lipogram",),
    ("acrostic",),
    ("tautogram",),
    ("word_count",),
    ("lipogram", "acrostic"),
    ("lipogram", "word_count"),
    ("tautogram", "word_count"),
    ("acrostic", "word_count"),
]
EVAL_COMBOS = TRAIN_COMBOS + [("lipogram", "acrostic", "word_count"), ("lipogram", "tautogram", "word_count")]

SYSTEM = {
    "fr": (
        "Tu es un écrivain de l'Oulipo. Tu respectes exactement les contraintes d'écriture demandées, dans un "
        "français correct et naturel. Réponds uniquement avec le texte demandé, sans titre, sans commentaire."
    ),
    "en": (
        "You are an Oulipo writer. You follow the requested writing constraints exactly, in correct and natural "
        "English. Reply with the requested text only, no title, no comment."
    ),
}


LENGTH_RULE = {
    "fr": f"Le texte fait au moins {FREE_LENGTH_MIN_WORDS} mots.",
    "en": f"The text is at least {FREE_LENGTH_MIN_WORDS} words long.",
}


def _split_of(key: str) -> str:
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return "eval" if (digest % 1000) / 1000 < EVAL_SHARE else "train"


def _pool(items: list[str], lang: str, split: str) -> list[str]:
    return [item for item in items if _split_of(f"{lang}:{item}") == split]


def _build_constraints(combo: tuple[str, ...], lang: str, split: str, rng: random.Random) -> list[Constraint]:
    acrostic_pool = _pool(ACROSTIC_WORDS[lang], lang, split)
    letter = None
    if "lipogram" in combo:
        # With an acrostic too, only letters that leave a word of the pool spellable.
        letters = [
            c
            for c in LIPOGRAM_LETTERS[lang]
            if "acrostic" not in combo or any(c not in w.lower() for w in acrostic_pool)
        ]
        letter = rng.choice(letters)
    built: list[Constraint] = []
    for kind in combo:
        if kind == "lipogram":
            built.append(Lipogram(letter))
        elif kind == "acrostic":
            words = [w for w in acrostic_pool if letter is None or letter not in w.lower()]
            built.append(Acrostic(rng.choice(words)))
        elif kind == "tautogram":
            starts = [c for c in TAUTOGRAM_LETTERS[lang] if c != letter]
            built.append(Tautogram(rng.choice(starts)))
        elif kind == "word_count":
            acrostic = next((c for c in built if isinstance(c, Acrostic)), None)
            low = 6 * len(acrostic.word) if acrostic else 12
            built.append(WordCount(rng.randint(low, low + 30)))
    return built


def build_prompt(lang: str, topic: str, constraints: list[Constraint]) -> list[dict]:
    if lang == "fr":
        head = f"Écris un court texte sur ce thème : {topic}."
        rules = "Contraintes :"
    else:
        head = f"Write a short text about this topic: {topic}."
        rules = "Constraints:"
    lines = [c.describe(lang) for c in constraints]
    if min_words_for([c.kind for c in constraints]) == FREE_LENGTH_MIN_WORDS:
        lines.append(LENGTH_RULE[lang])
    body = "\n".join(f"- {line}" for line in lines)
    return [{"role": "system", "content": SYSTEM[lang]}, {"role": "user", "content": f"{head}\n{rules}\n{body}"}]


def build_tasks(
    split: str, n: int, seed: int, langs: tuple[str, ...] = ("fr", "en"), combos: tuple[str, ...] | None = None
) -> list[dict]:
    """``n`` tasks cycling over ``langs`` and the split's constraint sets (or the ``combos`` named, "a+b" form)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    # The default draw keeps its seed string, so earlier runs regenerate the same tasks.
    filtered = langs != ("fr", "en") or combos
    rng = random.Random(
        f"{split}:{seed}:{','.join(langs)}:{','.join(combos or ())}" if filtered else f"{split}:{seed}"
    )
    combos = [tuple(c.split("+")) for c in combos] if combos else (TRAIN_COMBOS if split == "train" else EVAL_COMBOS)
    tasks = []
    for index in range(n):
        lang = langs[index % len(langs)]
        topic = rng.choice(_pool(TOPICS[lang], lang, split))
        combo = combos[(index // len(langs)) % len(combos)]
        constraints = _build_constraints(combo, lang, split, rng)
        tasks.append(
            {
                "id": f"{split}-{seed}-{index:05d}",
                "split": split,
                "lang": lang,
                "topic": topic,
                "combo": "+".join(combo),
                "constraints": [constraint_to_dict(c) for c in constraints],
                "messages": build_prompt(lang, topic, constraints),
            }
        )
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for task in build_tasks(args.split, args.n, args.seed):
        sys.stdout.write(json.dumps(task, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
