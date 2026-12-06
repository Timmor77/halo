"""Tool-use regression check: does the model still call the right function with the right arguments?

A seeded generator writes requests in French and English for four tools (weather, currency, timer, flights); the
model answers greedily with the tools in its chat template, and a call counts only if the function name and every
argument match exactly. The point is base vs trained on the same items, so a fine-tune that broke tool calling
shows up. ``python -m oulipo.tool_calls --model M --n 200 --out tool_calls.jsonl`` (needs vLLM).
"""

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount between two currencies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string", "description": "ISO 4217 code, e.g. EUR"},
                    "to_currency": {"type": "string", "description": "ISO 4217 code, e.g. AED"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": "Start a countdown timer.",
            "parameters": {
                "type": "object",
                "properties": {"minutes": {"type": "integer"}, "label": {"type": "string"}},
                "required": ["minutes", "label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search flights between two airports on a date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "IATA airport code"},
                    "destination": {"type": "string", "description": "IATA airport code"},
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    },
]

CITIES = ["Paris", "Lyon", "Tokyo", "Nairobi", "Lima", "Oslo", "Montreal", "Hanoi", "Cairo", "Seville"]
CURRENCIES = ["EUR", "USD", "AED", "JPY", "GBP", "CHF", "CAD", "INR"]
AIRPORTS = ["CDG", "JFK", "AUH", "NRT", "LHR", "YUL", "BCN", "SIN"]
LABELS = {"fr": ["pâtes", "thé", "lessive", "pause", "four"], "en": ["pasta", "tea", "laundry", "break", "oven"]}

TEMPLATES = {
    "get_weather": {
        "fr": "Quel temps fait-il à {city} ? Donne la température en {unit_fr}.",
        "en": "What's the weather like in {city}? Give me the temperature in {unit}.",
    },
    "convert_currency": {
        "fr": "Convertis {amount} {from_currency} en {to_currency}.",
        "en": "Convert {amount} {from_currency} to {to_currency}.",
    },
    "set_timer": {
        "fr": "Lance un minuteur de {minutes} minutes appelé « {label} ».",
        "en": "Start a {minutes}-minute timer called '{label}'.",
    },
    "search_flights": {
        "fr": "Cherche des vols de {origin} à {destination} le {date}.",
        "en": "Find flights from {origin} to {destination} on {date}.",
    },
}
UNIT_FR = {"celsius": "degrés Celsius", "fahrenheit": "degrés Fahrenheit"}


def build_items(n: int, seed: int) -> list[dict]:
    rng = random.Random(f"tools:{seed}")
    items = []
    for index in range(n):
        lang = ("fr", "en")[index % 2]
        name = TOOLS[(index // 2) % len(TOOLS)]["function"]["name"]
        if name == "get_weather":
            args = {"city": rng.choice(CITIES), "unit": rng.choice(["celsius", "fahrenheit"])}
            text = TEMPLATES[name][lang].format(unit_fr=UNIT_FR[args["unit"]], **args)
        elif name == "convert_currency":
            pair = rng.sample(CURRENCIES, 2)
            args = {"amount": rng.choice([12, 50, 99.5, 250, 1200]), "from_currency": pair[0], "to_currency": pair[1]}
            text = TEMPLATES[name][lang].format(**args)
        elif name == "set_timer":
            args = {"minutes": rng.randint(2, 45), "label": rng.choice(LABELS[lang])}
            text = TEMPLATES[name][lang].format(**args)
        else:
            pair = rng.sample(AIRPORTS, 2)
            date = f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            args = {"origin": pair[0], "destination": pair[1], "date": date}
            text = TEMPLATES[name][lang].format(**args)
        items.append({"id": f"tools-{seed}-{index:04d}", "lang": lang, "tool": name, "args": args, "request": text})
    return items


_MISTRAL_CALL_RE = re.compile(r"\[TOOL_CALLS\]\s*([A-Za-z_]\w*)\s*\[ARGS\]\s*(\{.*\})", re.DOTALL)


def parse_call(text: str) -> tuple[str, dict] | None:
    """The first tool call in a raw completion: Mistral's ``[TOOL_CALLS]name[ARGS]{...}``, or a JSON object or list
    holding ``name`` and ``arguments``; None when there is none."""
    match = _MISTRAL_CALL_RE.search(text)
    if match:
        try:
            return match.group(1), json.loads(match.group(2))
        except json.JSONDecodeError:
            return None
    start = text.find("[TOOL_CALLS]")
    body = text[start + len("[TOOL_CALLS]") :] if start >= 0 else text
    for opener in ("[", "{"):
        position = body.find(opener)
        if position < 0:
            continue
        try:
            value, _ = json.JSONDecoder().raw_decode(body[position:])
        except json.JSONDecodeError:
            continue
        call = value[0] if isinstance(value, list) and value else value
        if isinstance(call, dict) and "name" in call:
            arguments = call.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    return None
            return call["name"], arguments
    return None


def call_matches(item: dict, call: tuple[str, dict] | None) -> bool:
    if call is None or call[0] != item["tool"] or not isinstance(call[1], dict):
        return False
    for key, expected in item["args"].items():
        got = call[1].get(key)
        if isinstance(expected, str):
            if not isinstance(got, str) or got.strip().lower() != expected.lower():
                return False
        elif not isinstance(got, int | float) or float(got) != float(expected):
            return False
    return True


def main() -> None:
    from transformers import AutoConfig, AutoTokenizer  # noqa: PLC0415 - heavy; the parser above needs neither
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.inputs import TokensPrompt  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    items = build_items(args.n, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    config = AutoConfig.from_pretrained(args.model)
    extra = {"limit_mm_per_prompt": {"image": 0}} if hasattr(config, "vision_config") else {}
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, max_model_len=4096, **extra)
    prompts = []
    for item in items:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["request"]}], tools=TOOLS, add_generation_prompt=True, tokenize=True
        )
        prompts.append(TokensPrompt(prompt_token_ids=list(ids["input_ids"] if hasattr(ids, "input_ids") else ids)))
    params = SamplingParams(temperature=0.0, max_tokens=200, skip_special_tokens=False)
    outputs = llm.generate(prompts, params)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    hits = {}
    with open(args.out, "w", encoding="utf-8") as handle:
        for item, out in zip(items, outputs, strict=True):
            text = out.outputs[0].text
            ok = call_matches(item, parse_call(text))
            hits.setdefault("all", []).append(ok)
            hits.setdefault(item["lang"], []).append(ok)
            hits.setdefault(item["tool"], []).append(ok)
            handle.write(json.dumps({**item, "completion": text, "ok": ok}, ensure_ascii=False) + "\n")
    summary = {key: round(statistics.fmean(values), 4) for key, values in hits.items()}
    Path(args.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
