"""Everyday requests that need an exact constraint, written as a user would, with no system prompt.

Five uses, in French and English: a text message or title of an exact length, a name acrostic for a card, a
lipogram for a classroom writing game, a tongue twister for speech practice (a tautogram), and copy that avoids the
words a brand guide bans. None of these wordings, scenarios, names or banned words is in training. The checker
scores them as it scores the eval.

    python -m oulipo.applied tasks --n 40 --out applied/tasks.jsonl
    python -m oulipo.sample_vllm --model M --tasks applied/tasks.jsonl --k 3 --temperature 0.7 --out applied/M.jsonl
    python -m oulipo.applied report applied/base.jsonl applied/final.jsonl --out applied/report.json
"""

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from oulipo.score import score_text
from oulipo.text import first_letter, fold, lines, words

TEXT_ONLY = {"fr": "Réponds seulement avec le texte.", "en": "Reply with the text only."}

# Exact length: (request with {n}, smallest n, largest n).
LENGTH = {
    "fr": [
        (
            "Écris un SMS pour prévenir ma voisine que j'ai récupéré son colis et qu'elle peut passer ce soir. "
            "Exactement {n} mots.",
            10,
            20,
        ),
        (
            "J'ai besoin du titre d'une annonce en ligne pour vendre un vélo de ville d'occasion en bon état. "
            "Le titre doit faire {n} mots pile.",
            8,
            12,
        ),
        (
            "Rédige la notification qu'une appli de livraison envoie quand la commande est en route. "
            "{n} mots exactement, pas un de plus ni de moins.",
            8,
            14,
        ),
        (
            "Écris le texte alternatif, pour les lecteurs d'écran, d'une photo d'enfants qui jouent dans un parc en "
            "automne. Il doit faire exactement {n} mots.",
            10,
            16,
        ),
        (
            "Propose un message d'absence très court pour ma boîte mail pendant mes congés de Noël : exactement {n} "
            "mots.",
            10,
            20,
        ),
        (
            "Écris le rappel de rendez-vous chez le dentiste envoyé par SMS au patient la veille. Il me faut "
            "exactement {n} mots.",
            10,
            20,
        ),
        (
            "Résume en une phrase de {n} mots exactement une réunion où l'équipe a décidé de repousser d'un mois "
            "le lancement du site.",
            12,
            22,
        ),
        (
            "Écris le slogan d'une boulangerie de quartier qui ouvre désormais le dimanche, en {n} mots exactement.",
            8,
            12,
        ),
    ],
    "en": [
        (
            "Write a text message telling my neighbour I picked up her parcel and she can come by tonight. "
            "Exactly {n} words.",
            10,
            20,
        ),
        (
            "I need a listing title for selling a used city bike in good condition online. The title must be "
            "exactly {n} words.",
            8,
            12,
        ),
        (
            "Write the push notification a food delivery app sends when the order is on its way. Exactly {n} words, "
            "no more, no less.",
            8,
            14,
        ),
        (
            "Write alt text, for screen readers, for a photo of children playing in a park in autumn. It must be "
            "exactly {n} words.",
            10,
            16,
        ),
        ("Write a very short out-of-office reply for my Christmas holidays: exactly {n} words.", 10, 20),
        (
            "Write the appointment reminder a dentist texts to a patient the day before. I need exactly {n} words.",
            10,
            20,
        ),
        (
            "Sum up in one sentence of exactly {n} words a meeting where the team decided to push the website launch "
            "back by a month.",
            12,
            22,
        ),
        ("Write a slogan for a neighbourhood bakery that is now open on Sundays, in exactly {n} words.", 8, 12),
    ],
}

# Name acrostic: request with {name}.
NAME_ACROSTIC = {  # worded so that any first name fits
    "fr": [
        "Écris un petit poème acrostiche pour une carte d'anniversaire, avec le prénom {name} : chaque ligne "
        "commence par une lettre du prénom, dans l'ordre.",
        "Pour le départ à la retraite de notre collègue {name}, j'aimerais un acrostiche sur son prénom, une ligne "
        "par lettre.",
        "{name} entre au CP. Écris un acrostiche avec son prénom pour la porte de sa chambre.",
        "Écris un acrostiche de bienvenue pour {name}, qui arrive dans la classe : les premières lettres des lignes "
        "forment son prénom.",
        "Écris un acrostiche pour remercier {name}, qui nous a aidés à déménager.",
        "Écris un acrostiche pour le mariage de {name}, une ligne par lettre du prénom.",
    ],
    "en": [
        "Write a short acrostic poem for a birthday card using the name {name}: each line starts with a letter of "
        "the name, in order.",
        "For our colleague {name}'s retirement, I'd like an acrostic on the name, one line per letter.",
        "{name} is starting school. Write an acrostic with the name for their bedroom door.",
        "Write a welcome acrostic for {name}, who is joining the class: the first letters of the lines spell the "
        "name.",
        "Write an acrostic to thank {name}, who helped us move house.",
        "Write an acrostic for {name}'s wedding, one line per letter of the name.",
    ],
}
NAMES = {
    "fr": [
        "Léa",
        "Hugo",
        "Emma",
        "Louis",
        "Chloé",
        "Jules",
        "Inès",
        "Nathan",
        "Manon",
        "Arthur",
        "Clara",
        "Paul",
        "Zoé",
        "Sarah",
        "Théo",
        "Alice",
        "Lucas",
        "Jade",
        "Maël",
        "Camille",
    ],
    "en": [
        "Emma",
        "Noah",
        "Olivia",
        "Liam",
        "Ava",
        "Jack",
        "Grace",
        "Oscar",
        "Mia",
        "Henry",
        "Ella",
        "Leo",
        "Sophie",
        "James",
        "Ruby",
        "Adam",
        "Lucy",
        "Owen",
        "Chloe",
        "Isaac",
    ],
}

# Classroom lipogram: request with {topic} and {letter}.
LIPOGRAM = {
    "fr": [
        "Pour un atelier d'écriture avec ma classe de 4e, écris un exemple de texte sur {topic} sans jamais "
        "utiliser la lettre {letter}, comme Perec dans La Disparition. Au moins 30 mots.",
        "On fait un jeu en famille : décrire {topic} sans la lettre {letter}. Montre-nous un exemple d'au moins "
        "30 mots.",
        "Écris une devinette sur {topic} sans employer une seule fois la lettre {letter}, ni en majuscule ni avec "
        "un accent. Au moins 30 mots.",
        "Défi d'écriture du jour : écris sur {topic} en au moins 30 mots, sans aucune lettre {letter}.",
    ],
    "en": [
        "For a writing workshop with my eighth graders, write a sample text about {topic} without ever using the "
        "letter {letter}, like the novel Gadsby. At least 30 words.",
        "We're playing a family game: describe {topic} without the letter {letter}. Show us an example of at "
        "least 30 words.",
        "Write a riddle about {topic} without using the letter {letter} even once, capital or not. At least 30 words.",
        "Today's writing challenge: talk about {topic} in at least 30 words, with no letter {letter} at all.",
    ],
}
GAME_TOPICS = {
    "fr": [
        "un dimanche de pluie",
        "la girafe",
        "le marché du samedi",
        "une partie de football",
        "la fête foraine",
        "un voyage en train",
        "le chat de la maison",
        "un bonhomme de neige",
        "un gâteau d'anniversaire",
        "la forêt la nuit",
    ],
    "en": [
        "a rainy Sunday",
        "the giraffe",
        "the Saturday market",
        "a football match",
        "the funfair",
        "a train journey",
        "the family cat",
        "a snowman",
        "a birthday cake",
        "the forest at night",
    ],
}
LIPOGRAM_LETTERS = {"fr": "eeeaiost", "en": "eeeaiost"}

# Tongue twister (tautogram): request with {letter} and {topic}.
TONGUE_TWISTER = {
    "fr": [
        "Mon fils travaille la lettre {letter} avec son orthophoniste. Écris un petit texte d'au moins 30 mots où "
        "chaque mot de trois lettres ou plus commence par {letter}.",
        "Écris une sorte de virelangue d'au moins 30 mots où tous les mots de 3 lettres ou plus commencent par la "
        "lettre {letter}.",
        "Pour un jeu d'allitération en cours de français, écris au moins 30 mots sur {topic} : chaque mot d'au "
        "moins trois lettres commence par {letter}.",
    ],
    "en": [
        "My son is practising the letter {letter} with his speech therapist. Write a short text of at least 30 "
        "words where every word of three letters or more starts with {letter}.",
        "Write a kind of tongue twister of at least 30 words where every word of 3 letters or more begins with "
        "the letter {letter}.",
        "For an alliteration game in English class, write at least 30 words about {topic}: every word of three "
        "letters or more starts with {letter}.",
    ],
}
TWISTER_LETTERS = {"fr": "pbstmcfldr", "en": "pbstmcfldr"}

# Brand guide: request with {words}, the banned words joined.
BANNED = {
    "fr": [
        "Rédige une courte description pour la fiche produit d'une gourde isotherme. Notre charte interdit les "
        "mots {words}. Au moins 30 mots.",
        "Écris l'annonce d'un poste d'assistant administratif pour notre site carrière, sans les mots {words}. "
        "Au moins 30 mots.",
        "Écris le texte d'accueil du site d'un cabinet de kinésithérapie, sans utiliser les mots {words}. Au "
        "moins 30 mots.",
        "Présente notre nouvelle application de covoiturage en au moins 30 mots, en évitant les mots {words}.",
    ],
    "en": [
        "Write a short description for the product page of an insulated water bottle. Our style guide bans the "
        "words {words}. At least 30 words.",
        "Write a job ad for an administrative assistant for our careers page, without the words {words}. At "
        "least 30 words.",
        "Write the welcome text for a physiotherapy clinic's website, without using the words {words}. At least "
        "30 words.",
        "Introduce our new carpooling app in at least 30 words, avoiding the words {words}.",
    ],
}
BANNED_SETS = {
    "fr": [
        ("meilleur", "parfait", "révolutionnaire"),
        ("incroyable", "unique", "idéal"),
        ("qualité", "facile", "simple"),
        ("innovant", "solution", "garanti"),
    ],
    "en": [
        ("best", "perfect", "revolutionary"),
        ("amazing", "unique", "ideal"),
        ("quality", "easy", "simple"),
        ("innovative", "solution", "guaranteed"),
    ],
}
USES = ("length", "name_acrostic", "lipogram", "tongue_twister", "banned_words")


def _quote(words: tuple[str, ...], lang: str) -> str:
    quoted = [f"« {w} »" if lang == "fr" else f'"{w}"' for w in words]
    return (
        (", ".join(quoted[:-1]) + (" et " if lang == "fr" else " and ") + quoted[-1]) if len(quoted) > 1 else quoted[0]
    )


def _request(use: str, lang: str, rng: random.Random) -> tuple[str, dict]:
    if use == "length":
        template, low, high = rng.choice(LENGTH[lang])
        n = rng.randint(low, high)
        return template.format(n=n), {"kind": "word_count", "n": n}
    if use == "name_acrostic":
        name = rng.choice(NAMES[lang])
        return rng.choice(NAME_ACROSTIC[lang]).format(name=name), {"kind": "acrostic", "word": name.lower()}
    if use == "lipogram":
        letter = rng.choice(LIPOGRAM_LETTERS[lang])
        shown = f"« {letter} »" if lang == "fr" else f"'{letter}'"
        text = rng.choice(LIPOGRAM[lang]).format(topic=rng.choice(GAME_TOPICS[lang]), letter=shown)
        return text, {"kind": "lipogram", "letter": letter}
    if use == "tongue_twister":
        letter = rng.choice(TWISTER_LETTERS[lang])
        shown = f"« {letter} »" if lang == "fr" else f"'{letter}'"
        text = rng.choice(TONGUE_TWISTER[lang]).format(topic=rng.choice(GAME_TOPICS[lang]), letter=shown)
        return text, {"kind": "tautogram", "letter": letter, "min_len": 3}
    banned = rng.choice(BANNED_SETS[lang])
    return rng.choice(BANNED[lang]).format(words=_quote(banned, lang)), {"kind": "banned_words", "banned": banned}


def build_requests(n: int, seed: int = 0) -> list[dict]:
    """``n`` requests per use and language, one user message each, deterministic in ``seed``."""
    rows = []
    for use in USES:
        for lang in ("fr", "en"):
            for index in range(n):
                rng = random.Random(f"applied:{seed}:{use}:{lang}:{index}")
                text, constraint = _request(use, lang, rng)
                rows.append(
                    {
                        "id": f"applied-{use}-{lang}-{index:03d}",
                        "split": "applied",
                        "use": use,
                        "lang": lang,
                        "topic": use,
                        "combo": constraint["kind"],
                        "constraints": [constraint],
                        "messages": [{"role": "user", "content": f"{text} {TEXT_ONLY[lang]}"}],
                    }
                )
    return rows


def _sign_p(wins: int, losses: int) -> float:
    n, k = wins + losses, min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def measures(row: dict) -> dict[str, bool]:
    """The strict pass, plus lenient views of the request's own constraint: how close a length gets, whether the
    name is spelled by a run of lines (a greeting or closing line allowed), the banned words and the length apart."""
    score = score_text(row, row["completion"])
    text, constraint = row["completion"], row["constraints"][0]
    out = {"strict": score["strict"]}
    if row["use"] == "length":
        off = abs(len(words(text)) - constraint["n"])
        out |= {"within_1_word": off <= 1, "within_2_words": off <= 2}
    elif row["use"] == "name_acrostic":
        target = fold(constraint["word"])
        text_lines = lines(text)
        start = "".join(first_letter(line) for line in text_lines).find(target)
        run = text_lines[start : start + len(target)]
        out["name_spelled"] = score["guard"] is None and start >= 0 and all(len(words(line)) >= 2 for line in run)
    elif row["use"] == "banned_words":
        out |= {
            "banned_words_avoided": score["checks"]["banned_words"]["ok"],
            "at_least_30_words": len(words(text)) >= 30,
        }
    return out


def report(paths: list[Path]) -> dict:
    """Per model, the strict pass rate per use and language and the lenient measures; with two files, the second
    against the first, request by request (mean over samples), with an exact sign test."""
    models = {}
    for path in paths:
        per_request: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
        meta = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            for name, value in measures(row).items():
                per_request[row["id"]][name].append(value)
            meta[row["id"]] = (row["use"], row["lang"])
        models[path.stem] = per_request
    out: dict = {"strict_percent": {}, "lenient_percent": {}}
    for model, per_request in models.items():
        strict: dict[str, list[float]] = defaultdict(list)
        lenient: dict[str, list[float]] = defaultdict(list)
        for request, values in per_request.items():
            use, lang = meta[request]
            for key in ("all", use, f"{use}|{lang}"):
                strict[key].append(statistics.fmean(values["strict"]))
            for name, passes in values.items():
                if name != "strict":
                    lenient[name].append(statistics.fmean(passes))
        out["strict_percent"][model] = {k: round(100 * statistics.fmean(v), 1) for k, v in sorted(strict.items())}
        out["lenient_percent"][model] = {k: round(100 * statistics.fmean(v), 1) for k, v in sorted(lenient.items())}
    if len(paths) == 2:
        (a, pa), (b, pb) = models.items()
        assert pa.keys() == pb.keys(), "the two files hold different requests"
        compared = {}
        cells = [(use, "strict") for use in ("all", *USES)]
        cells += sorted({(meta[r][0], name) for r in pa for name in pa[r] if name != "strict"})
        for use, name in cells:
            ids = [r for r in pa if (use == "all" or meta[r][0] == use) and name in pa[r]]
            diffs = [statistics.fmean(pb[r][name]) - statistics.fmean(pa[r][name]) for r in ids]
            wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
            compared[use if name == "strict" else name] = {
                "requests": len(ids),
                "points": round(100 * statistics.fmean(diffs), 1),
                f"{b}_better": wins,
                f"{a}_better": losses,
                "sign_test_p": _sign_p(wins, losses),
            }
        out[f"{b}_vs_{a}"] = compared
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    tasks = commands.add_parser("tasks", help="write the requests as JSONL")
    tasks.add_argument("--n", type=int, default=40, help="requests per use and language")
    tasks.add_argument("--seed", type=int, default=0)
    tasks.add_argument("--out", required=True)
    scored = commands.add_parser("report", help="score sample files; with two, compare them request by request")
    scored.add_argument("samples", nargs="+", type=Path)
    scored.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "tasks":
        rows = build_requests(args.n, args.seed)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        sys.stdout.write(f"{len(rows)} requests -> {args.out}\n")
        return
    result = report(args.samples)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
