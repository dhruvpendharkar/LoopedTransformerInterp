"""Counterbalanced crossed-donor lookup tasks with executable ground truth."""

from __future__ import annotations

import random
import string

from .datasets import Example
from .io import digest

LABELS = "ABCD"


def follow(rules, start, hops):
    for _ in range(hops):
        start = rules[start]
    return start


def _graphs(rng, hops, distractors):
    nodes = list(string.ascii_uppercase[4:])  # Entity names never equal choice labels.
    rng.shuffle(nodes)
    needed = 1 + hops + 1 + 2 * (hops - 1) + 1 + distractors
    if hops < 2 or distractors < 0 or needed > len(nodes):
        raise ValueError("Lookup task exceeds the distinct-entity budget")
    subject = nodes.pop()
    path = [subject] + [nodes.pop() for _ in range(hops)]
    bridge = nodes.pop()
    counter = [bridge] + [nodes.pop() for _ in range(hops - 1)]
    donor = [bridge] + [nodes.pop() for _ in range(hops - 1)]
    answers = [path[-1], counter[-1], donor[-1], nodes.pop()]
    rules = dict(zip(path[:-1], path[1:], strict=True))
    rules.update(zip(counter[:-1], counter[1:], strict=True))
    rules.update(zip(donor[1:-1], donor[2:], strict=True))
    for _ in range(distractors):
        rules[nodes.pop()] = rng.choice(list(string.ascii_uppercase[4:]))
    changed = dict(rules)
    changed[subject] = bridge
    changed[bridge] = donor[1]
    order = list(rules)
    rng.shuffle(order)
    assert follow(rules, subject, hops) == answers[0]
    assert follow(changed, subject, hops) == answers[2]
    assert follow(rules, bridge, hops - 1) == answers[1]
    return subject, bridge, rules, changed, order, answers


def _example(id, subject, rules, order, answers, answer, hops, permutation, rng):
    choices = list(answers)
    rng.shuffle(choices)
    choices = choices[permutation % 4 :] + choices[: permutation % 4]
    prompt = "Use only these lookup rules. Each listed node has one successor.\n"
    prompt += "\n".join(f"{key} -> {rules[key]}" for key in order)
    marker = f"Starting at node {subject}"
    prompt += f"\n{marker}, follow exactly {hops} links. Which node do you reach?\n"
    prompt += "\n".join(f"{label}. {value}" for label, value in zip(LABELS, choices, strict=True))
    prompt += "\nReply with only the choice letter."
    return dict(
        example=Example(
            id,
            "lookup",
            prompt,
            LABELS[choices.index(answer)],
            metadata={"source": "crossed-lookup", "answer_format": "choice"},
        ).to_dict(),
        choices=choices,
        answer=answer,
        subject=subject,
        marker=marker,
        rules=rules,
    )


def generate(config, *, pilot, selection=None):
    study = config["lookup"]
    if set(study["pilot_seeds"]) & set(study["main_seeds"]):
        raise ValueError("Pilot and main seeds must be disjoint")
    seeds = study["pilot_seeds"] if pilot else study["main_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Dataset seeds must be nonempty and unique")
    count = study["pilot_families_per_arm"] if pilot else study["main_families_per_seed"]
    arms = study["arms"] if pilot else [selection["arm"]]
    prefixes = (
        list(enumerate(study["response_prefixes"]))
        if pilot
        else [(selection["prefix_index"], selection["response_prefix"])]
    )
    rows = []
    for seed in seeds:
        for arm in arms:
            hops, distractors = arm["hops"], arm["distractors"]
            for index in range(count):
                family = f"lookup-{seed}-h{hops}-d{distractors}-{index:04d}"
                family_seed = int(digest(family)[:16], 16)
                rng = random.Random(family_seed)
                subject, bridge, recipient, donor, order, answers = _graphs(rng, hops, distractors)
                us, _, ur, _, uorder, uanswers = _graphs(rng, hops, distractors)
                role_seeds = [rng.randrange(2**32) for _ in range(3)]
                for permutation in range(study["permutations"]):
                    for prefix_index, prefix in prefixes:
                        id = f"{family}-p{permutation}-f{prefix_index}"
                        roles = {}
                        for n, (name, subj, rules, ordering, options, answer) in enumerate(
                            (
                                ("recipient", subject, recipient, order, answers, answers[0]),
                                ("donor", subject, donor, order, answers, answers[2]),
                                ("unrelated", us, ur, uorder, uanswers, uanswers[0]),
                            )
                        ):
                            p = -permutation if name == "donor" else permutation
                            roles[name] = _example(
                                id + "." + name,
                                subj,
                                rules,
                                ordering,
                                options,
                                answer,
                                hops,
                                p,
                                random.Random(role_seeds[n]),
                            )
                        row = dict(
                            id=id,
                            family_id=family,
                            seed=seed,
                            permutation=permutation,
                            arm=arm,
                            prefix_index=prefix_index,
                            response_prefix=prefix,
                            counterfactual_answer=answers[1],
                            donor_answer=answers[2],
                            donor_bridge=bridge,
                            roles=roles,
                        )
                        validate_case(row)
                        rows.append(row)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate case IDs; check seeds, arms, prefixes and permutations")
    return rows


def validate_case(row):
    hops = row["arm"]["hops"]
    for role in row["roles"].values():
        if follow(role["rules"], role["subject"], hops) != role["answer"]:
            raise ValueError("Invalid generated ground truth")
        if len(set(role["choices"])) != 4 or role["answer"] not in role["choices"]:
            raise ValueError("Choice answers must be distinct and include ground truth")
        if role["choices"][LABELS.index(role["example"]["answer"])] != role["answer"]:
            raise ValueError("Label/semantic answer mismatch")
    recipient, donor = row["roles"]["recipient"], row["roles"]["donor"]
    if follow(recipient["rules"], row["donor_bridge"], hops - 1) != row["counterfactual_answer"]:
        raise ValueError("Counterfactual lookup mismatch")
    if len({recipient["answer"], row["counterfactual_answer"], donor["answer"]}) != 3:
        raise ValueError("Correct, redirected, and copied answers must be distinguishable")


def encode_role(tokenizer, settings, role, device="cpu", processor=None):
    from .model_wrapper import encode_prompt

    encoded = encode_prompt(tokenizer, settings, Example(**role["example"]), device, processor)
    ids = []
    prefix = settings.get("answer_prefix", "")
    prompt_ids = encoded.inputs["input_ids"][0].tolist()
    for label in LABELS:
        full = tokenizer.encode(encoded.rendered + prefix + label, add_special_tokens=False)
        if full[: len(prompt_ids)] != prompt_ids or len(full) != len(prompt_ids) + 1:
            raise ValueError(f"Choice {label} must be one contextual continuation token")
        ids.append(full[-1])
    if len(set(ids)) != 4:
        raise ValueError("Choice token IDs must be distinct")
    marker = role["marker"]
    end = encoded.rendered.rindex(marker) + len(marker)
    offsets = tokenizer(encoded.rendered, add_special_tokens=False, return_offsets_mapping=True)[
        "offset_mapping"
    ]
    positions = [i for i, (a, b) in enumerate(offsets) if a < end and b > end - 1]
    if len(positions) != 1:
        raise ValueError("Query subject must map unambiguously to one token")
    return (
        encoded,
        dict(zip(LABELS, ids, strict=True)),
        {
            "query_subject": positions[0],
            "final": len(prompt_ids) - 1,
        },
    )
