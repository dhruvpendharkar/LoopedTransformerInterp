"""Reproducible synthetic tasks and explicit adapters for local/Hugging Face data."""

from __future__ import annotations

import itertools
import random
from collections import deque
from dataclasses import asdict, dataclass, field

from .io import read_jsonl


@dataclass
class Example:
    id: str
    family: str
    prompt: str
    answer: str
    bridge: str | None = None
    pair_id: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def load_examples(path):
    rows = [Example(**r) for r in read_jsonl(path)]
    if len({r.id for r in rows}) != len(rows):
        raise ValueError("Example IDs must be unique")
    for row in rows:
        if not row.answer or not row.prompt or not row.family:
            raise ValueError(f"Missing prompt, answer, or family: {row.id}")
    return rows


def _choices(rng, answer, distractors):
    values = list(
        dict.fromkeys([str(answer)] + [str(x) for x in distractors if str(x) != str(answer)])
    )[:4]
    if len(values) != 4:
        raise ValueError("Need four distinct options")
    rng.shuffle(values)
    text = "\n".join(f"{chr(65 + i)}. {v}" for i, v in enumerate(values))
    return text, chr(65 + values.index(str(answer))), values


def generate_synthetic(count=4000, seed=42, answer_format="choice"):
    """Balanced arithmetic, BFS, ordering, and contextual two-hop tasks.

    All use MC labels to avoid first-subword collisions. Every arithmetic pair
    differs in one operand; pairs share choices so answer labels are causal targets.
    """
    if answer_format not in {"choice", "direct"}:
        raise ValueError("answer_format must be choice or direct")
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    rows = []
    for index in range((count + 7) // 8):
        a, b, c, d = rng.randint(2, 30), rng.randint(2, 30), rng.randint(2, 6), rng.randint(1, 9)
        first, second = (a + b) * c - d, (a + b) * (c + 1) - d
        opts = [first, second, first + d, first - (a + b)]
        rng.shuffle(opts)
        for member, multiplier in enumerate((c, c + 1)):
            answer = (a + b) * multiplier - d
            prompt = f"Compute ({a} + {b}) * {multiplier} - {d}.\n" + "\n".join(
                f"{chr(65 + i)}. {v}" for i, v in enumerate(opts)
            )
            rows.append(
                Example(
                    f"math-{index}-{member}",
                    "arithmetic",
                    prompt + "\nReturn only the choice letter.\nAnswer:",
                    chr(65 + opts.index(answer)),
                    str(a + b),
                    f"math-{index}-{1 - member}",
                    {"intermediate": a + b, "options": opts, "source": "synthetic"},
                )
            )
        for member in range(2):
            nodes = list("ABCDEFGH")
            rng.shuffle(nodes)
            edges = {(nodes[j], nodes[j + 1]) for j in range(7)}
            edges |= {(u, v) for u in nodes for v in nodes if u != v and rng.random() < 0.08}
            start, target = nodes[0], nodes[-1]
            distance, parent = {start: 0}, {}
            queue = deque([start])
            while queue:
                u = queue.popleft()
                for v in sorted(v for x, v in edges if x == u):
                    if v not in distance:
                        distance[v], parent[v] = distance[u] + 1, u
                        queue.append(v)
            path = [target]
            while path[-1] != start:
                path.append(parent[path[-1]])
            options, answer, values = _choices(rng, distance[target], range(8))
            prompt = f"Directed edges: {', '.join(f'{u}->{v}' for u, v in sorted(edges))}.\nWhat is the shortest-path length from {start} to {target}?\n{options}\nReturn only the choice letter.\nAnswer:"
            rows.append(
                Example(
                    f"bfs-{index}-{member}",
                    "bfs",
                    prompt,
                    answer,
                    path[-2],
                    metadata={
                        "source": "synthetic",
                        "path": list(reversed(path)),
                        "options": values,
                    },
                )
            )
            items = list("WXYZ")
            rng.shuffle(items)
            constraints = [(items[j], items[j + 1]) for j in range(3)]
            rng.shuffle(constraints)
            valid = [
                p
                for p in itertools.permutations("WXYZ")
                if all(p.index(x) < p.index(y) for x, y in constraints)
            ]
            assert len(valid) == 1
            position = rng.randrange(4)
            prompt = "Four items occupy positions 1 through 4, left to right. " + " ".join(
                f"{x} is left of {y}." for x, y in constraints
            )
            prompt += f" Which item is in position {position + 1}?\n" + "\n".join(
                f"{chr(65 + j)}. {v}" for j, v in enumerate("WXYZ")
            )
            rows.append(
                Example(
                    f"logic-{index}-{member}",
                    "deduction",
                    prompt + "\nReturn only the choice letter.\nAnswer:",
                    chr(65 + "WXYZ".index(valid[0][position])),
                    metadata={"source": "synthetic", "solution": valid[0], "options": list("WXYZ")},
                )
            )
            # Contextual lookup uses invented facts, not unverified factual trivia.
            countries, capitals = ["Luma", "Neri", "Sova", "Tavi"], ["Daro", "Mika", "Pelo", "Runi"]
            rng.shuffle(capitals)
            country = rng.choice(countries)
            facts = [
                f"The capital of {x} is {y}." for x, y in zip(countries, capitals, strict=True)
            ]
            rng.shuffle(facts)
            options, answer, values = _choices(rng, capitals[countries.index(country)], capitals)
            prompt = f"Use these facts: Alex was born in {country}. " + " ".join(facts)
            prompt += f" What is the capital of Alex's birth country?\n{options}\nReturn only the choice letter.\nAnswer:"
            rows.append(
                Example(
                    f"hop-{index}-{member}",
                    "multihop",
                    prompt,
                    answer,
                    country,
                    metadata={"source": "synthetic-context", "options": values},
                )
            )
    rows = rows[:count]
    for row in rows:
        row.metadata["answer_format"] = answer_format
        if answer_format == "direct":
            row.answer = str(row.metadata["options"][ord(row.answer) - 65])
            row.prompt = row.prompt.split("\nA.", 1)[0] + "\nReturn only the answer.\nAnswer:"
            row.id += ".direct"
            if row.pair_id:
                row.pair_id += ".direct"
    return rows


def adapt_record(record, source, index):
    """Convert official dataset rows without silently guessing correct-answer fields."""
    rng = random.Random(index)
    metadata = {"source": source}
    if source == "gpqa":
        answer = record["Correct Answer"]
        options, label, values = _choices(
            rng, answer, [record[f"Incorrect Answer {i}"] for i in (1, 2, 3)]
        )
        prompt = record["Question"] + "\n" + options
        metadata["options"] = values
        return Example(
            f"gpqa-{index}",
            "gpqa",
            prompt + "\nReturn only the choice letter.\nAnswer:",
            label,
            metadata=metadata,
        )
    if source == "mmlu_pro":
        if record["category"] not in {"math", "physics", "computer science", "logic"}:
            return None
        values = record["options"]
        prompt = (
            record["question"]
            + "\n"
            + "\n".join(f"{chr(65 + i)}. {v}" for i, v in enumerate(values))
        )
        metadata.update(options=values, category=record["category"])
        return Example(
            f"mmlu-{record.get('question_id', index)}",
            "mmlu_pro",
            prompt + "\nReturn only the choice letter.\nAnswer:",
            record["answer"],
            metadata=metadata,
        )
    if source == "bbh":
        target = str(record["target"]).strip().strip("()")
        return Example(
            f"bbh-{index}",
            "bbh",
            record["input"] + "\nReturn only the answer, without parentheses.\nAnswer:",
            target,
            metadata=metadata,
        )
    if source == "musique":
        context = "\n".join(
            p["paragraph_text"] for p in record["paragraphs"] if p.get("is_supporting", True)
        )
        decomposition = record.get("question_decomposition", [])
        bridge = decomposition[0]["answer"] if decomposition else None
        # Open answers deliberately remain open; tokenizer validation controls inclusion.
        return Example(
            f"musique-{record.get('id', index)}",
            "multihop",
            context + "\n" + record["question"] + "\nReturn only the answer.\nAnswer:",
            record["answer"],
            bridge,
            metadata=metadata,
        )
    raise ValueError(f"Unknown adapter {source}")
