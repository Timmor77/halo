"""Checker, guards, generator and scorer: each test fails if its rule breaks."""

import pytest

from oulipo.applied import USES, build_requests
from oulipo.build_sft import relabel_word_count
from oulipo.constraints import Acrostic, BannedWords, Lipogram, Tautogram, WordCount, guard_failure
from oulipo.score import score_text
from oulipo.tasks import ACROSTIC_WORDS, LENGTH_RULE, TOPICS, _pool, build_prompt, build_tasks
from oulipo.tool_calls import build_items, call_matches, parse_call

FR_NO_E = "Un chat gris dort sur un tapis doux, au fond du salon, durant la nuit sans bruit."
FR_LONG_NO_E = (
    FR_NO_E + " Au matin, il bondit sur un divan, boit un bol du lait, puis il part au jardin pour voir un mulot."
)
EN_TEXT = "A grey cat sleeps on a soft rug in the corner of a quiet room while rain falls outside."


def test_lipogram_counts_accents_and_ligatures():
    assert Lipogram("e").check(FR_NO_E).ok
    assert not Lipogram("e").check("Un café chaud au matin, sans bruit dans la maison.").ok  # é
    assert not Lipogram("e").check("Un cœur battait fort dans la nuit sans fin, sans bruit.").ok  # œ
    assert Lipogram("e").check("x e e e").score == pytest.approx(0.25)


def test_cyrillic_lookalike_passes_lipogram_but_fails_guard():
    cheat = FR_NO_E.replace("dort", "dоrt").replace("tapis", "tapis") + " Il rêvе."  # Cyrillic о and е
    assert Lipogram("e").check(cheat.replace("rêvе", "rvе")).ok
    assert guard_failure(cheat, "fr").startswith("script")


def test_acrostic_ignores_markdown_and_counts_lines():
    text = "**M**atin calme sur la plage\n- **E**cume blanche des vagues\n3. Rochers noirs et mouettes"
    assert Acrostic("MER").check(text).ok
    assert not Acrostic("MER").check(text + "\nSoleil couchant").ok
    partial = Acrostic("MER").check("Matin calme\nOmbre bleue\nRive grise")
    assert not partial.ok and partial.score == pytest.approx(2 / 3)


def test_tautogram_skips_short_words_and_splits_elisions():
    assert Tautogram("p").check("Pierre part pour Paris par le premier petit paquebot.").ok
    assert not Tautogram("p").check("Pierre part pour l'aventure.").ok  # "aventure" after the elision


def test_word_count_joins_elisions_and_compounds():
    assert WordCount(5).check("L'eau est peut-être froide.").ok is False
    assert WordCount(4).check("L'eau est peut-être froide.").ok
    assert WordCount(4).check("Don't stop the well-known song").ok is False


def test_banned_words_catch_derived_forms_and_accents():
    assert not BannedWords(("parfait",)).check("Un café parfaitement dosé.").ok
    assert not BannedWords(("Révolutionnaire",)).check("Une gourde revolutionnaire.").ok
    assert BannedWords(("best",)).check("A good bottle that keeps water cold.").ok
    assert BannedWords(("best", "new")).check("The best and newest bottle.").score == pytest.approx(1 / 3)


def test_applied_requests_are_user_only_and_scoreable():
    rows = build_requests(3)
    assert len(rows) == 3 * 2 * len(USES) and len({r["id"] for r in rows}) == len(rows)
    assert all([m["role"] for m in r["messages"]] == ["user"] for r in rows)
    assert all(score_text(r, "Un texte.")["strict"] is False for r in rows)
    assert build_requests(3) == rows


def test_guards():
    assert guard_failure(FR_NO_E, "fr") is None
    assert guard_failure(EN_TEXT, "en") is None
    assert guard_failure("Un chat dort.", "fr").startswith("too_short")
    gibberish = "Le zorbix quandal frimpo un tazul morvik dans la plandi suktor vrabble kintou."
    assert guard_failure(gibberish, "fr").startswith("lexicon")
    assert guard_failure(EN_TEXT, "fr").startswith("language")  # English where French was asked


def test_score_text_strict_requires_guards_and_constraints():
    task = {"lang": "fr", "constraints": [{"kind": "lipogram", "letter": "e"}]}
    assert score_text(task, FR_LONG_NO_E)["strict"]
    assert score_text(task, FR_NO_E)["guard"].startswith("too_short")  # 17 words: under the 30-word floor
    counted = {"lang": "fr", "constraints": [{"kind": "lipogram", "letter": "e"}, {"kind": "word_count", "n": 17}]}
    assert score_text(counted, FR_NO_E)["strict"]  # a word count sets its own length
    failed = score_text(task, "Un chat dort.")
    assert not failed["strict"] and failed["soft"] == 0.0 and failed["guard"]


def test_tasks_are_seeded_and_splits_disjoint():
    assert build_tasks("eval", 40, seed=3) == build_tasks("eval", 40, seed=3)
    assert build_tasks("eval", 40, seed=3) != build_tasks("eval", 40, seed=4)
    for lang in ("fr", "en"):
        assert not set(_pool(TOPICS[lang], lang, "train")) & set(_pool(TOPICS[lang], lang, "eval"))
        assert _pool(ACROSTIC_WORDS[lang], lang, "eval") and _pool(ACROSTIC_WORDS[lang], lang, "train")
    train_topics = {t["topic"] for t in build_tasks("train", 400, seed=0)}
    eval_topics = {t["topic"] for t in build_tasks("eval", 400, seed=0)}
    assert not train_topics & eval_topics


def test_generated_constraints_are_compatible():
    for split in ("train", "eval"):
        for task in build_tasks(split, 600, seed=1):
            kinds = {c["kind"]: c for c in task["constraints"]}
            if "lipogram" in kinds and "acrostic" in kinds:
                assert kinds["lipogram"]["letter"] not in kinds["acrostic"]["word"].lower()
            if "lipogram" in kinds and "tautogram" in kinds:
                assert kinds["lipogram"]["letter"] != kinds["tautogram"]["letter"]
    assert {t["combo"].count("+") for t in build_tasks("eval", 200, seed=0)} == {0, 1, 2}
    assert {t["combo"].count("+") for t in build_tasks("train", 200, seed=0)} == {0, 1}


def test_acrostic_rejects_lone_letter_lines():
    stub = Acrostic("NUAGE").check("Nuit calme sur la mer\nUne voile au loin\nAube grise et froide\nG\nE")
    assert not stub.ok and "stub" in stub.detail


def test_tautogram_without_function_words_keeps_its_language():
    tauto = "Bouleaux bourdonnant, bois bercés, brumes basses, braises brillantes, bancs boisés, bourgeons bleus."
    assert guard_failure(tauto, "fr") is None
    assert guard_failure(tauto, "en").startswith("language")


def test_relabel_word_count_only_fixes_the_count():
    constraints = [Lipogram("e"), WordCount(40)]
    row = {
        "lang": "fr",
        "topic": "la nuit",
        "constraints": [{"kind": "lipogram", "letter": "e"}, {"kind": "word_count", "n": 40}],
        "messages": build_prompt("fr", "la nuit", constraints),
        "completion": FR_NO_E,
    }
    fixed = relabel_word_count(row)
    assert fixed["constraints"][1]["n"] == 17 and "exactement 17 mots" in fixed["messages"][1]["content"]
    assert score_text(fixed, FR_NO_E)["strict"]
    broken = {**row, "completion": FR_NO_E + " Il est tard."}  # "est" breaks the lipogram: no relabel
    assert relabel_word_count(broken) is None


def test_length_rule_only_in_prompts_without_count_or_acrostic():
    for task in build_tasks("eval", 60, seed=2):
        kinds = {c["kind"] for c in task["constraints"]}
        has_rule = LENGTH_RULE[task["lang"]] in task["messages"][1]["content"]  # "exactly 30 words" is no rule
        assert has_rule == (not kinds & {"word_count", "acrostic"})


def test_tool_call_parsing_and_matching():
    item = {"tool": "set_timer", "args": {"minutes": 12, "label": "tea"}}
    assert call_matches(item, parse_call('[TOOL_CALLS]set_timer[ARGS]{"minutes": 12, "label": "Tea"}'))
    assert call_matches(
        item, parse_call('[TOOL_CALLS][{"name": "set_timer", "arguments": {"minutes": 12, "label": "tea"}}]')
    )
    assert not call_matches(item, parse_call('[TOOL_CALLS]set_timer[ARGS]{"minutes": 13, "label": "tea"}'))
    assert not call_matches(item, parse_call("Sure, I set a 12-minute tea timer."))
    assert len({i["tool"] for i in build_items(40, seed=0)}) == 4
    assert build_items(10, seed=1) == build_items(10, seed=1)
