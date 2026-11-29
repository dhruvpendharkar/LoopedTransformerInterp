from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .coda_lens import run_coda
from .datasets import Example, load_examples
from .gate_logger import GateLogger
from .interventions import (
    BankCapture,
    BankPatch,
    GateIntervention,
    Intervention,
    default_interventions,
)
from .io import Journal, digest, file_digest, read_jsonl, write_json
from .metrics import token_metrics
from .model_wrapper import InvalidExample, ModelWrapper


def selected_rows(path, stage):
    if stage in {"screen", "smoke"}:
        return [{"id": e.id, "example": e.to_dict()} for e in load_examples(path)]
    rows = list(read_jsonl(path))
    if stage == "means":
        rows = [r for r in rows if r["cohort"] == "Loop-Invariant"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Input contains duplicate IDs")
    return rows


def _screen(wrapper, encoded, settings):
    scores = {}
    if not {1, 2, 3} <= set(settings["passes"]):
        raise ValueError("Cohort screening requires passes 1, 2, and 3")
    for t in settings["passes"]:
        z = wrapper.forward(encoded, t)
        scores[str(t)] = token_metrics(z, encoded.target, {"bridge": encoded.bridge})
        scores[str(t)]["prediction_text"] = wrapper.tokenizer.decode([scores[str(t)]["prediction"]])
        if len(encoded.answer_ids) > 1:
            scores[str(t)]["sequence_log_probability"] = wrapper.sequence_log_probability(
                encoded, t
            )
    return {
        "scores": scores,
        "answer_ids": encoded.answer_ids,
        "answer_scoring": "single-token" if len(encoded.answer_ids) == 1 else "first-token-only",
    }


def _gate_readout(wrapper, encoded, passes, save_vectors=False):
    with GateLogger(wrapper, save_vectors=save_vectors) as logger:
        z = wrapper.forward(encoded, passes)
    expected = max(passes - 1, 0) * (wrapper.end - wrapper.start) * 4
    if len(logger.records) != expected or len(logger.routing) != expected:
        raise RuntimeError(
            f"Unexpected gate hook count: expected {expected}, got {len(logger.records)}"
        )
    return {
        "scores": token_metrics(z, encoded.target),
        "gates": logger.records,
        "routing": logger.routing,
    }, logger.vectors


def _intervene(wrapper, encoded, settings, means):
    passes = settings["passes"]
    if not settings["target_passes"] or max(settings["target_passes"]) > passes:
        raise ValueError("Intervention target passes must be present in this run")
    clean = wrapper.forward(encoded, passes)
    baseline = token_metrics(clean, encoded.target)
    experiments = default_interventions(settings)
    if means is not None:
        experiments.append(
            Intervention(
                "mean_message",
                "mean_message",
                tuple(settings["target_passes"]),
                tuple(settings["channels"]),
                positions=settings["positions"],
            )
        )
    output = []
    for spec in experiments:
        with GateIntervention(wrapper, spec, means) as session:
            # Broken answer formatting is a valid causal effect, scored as wrong.
            z = wrapper.forward(encoded, passes, validate_answer_boundary=False)
        if session.hits == 0:
            raise RuntimeError(f"Intervention {spec.name} did not execute")
        metrics = token_metrics(z, encoded.target)
        metrics.update(
            name=spec.name,
            positions=spec.positions,
            target_passes=list(spec.passes),
            channels=list(spec.channels),
            hits=session.hits,
            delta_margin=metrics["margin"] - baseline["margin"],
            delta_probability=metrics["target_probability"] - baseline["target_probability"],
        )
        if spec.kind == "scale_message" and spec.scale == 1:
            error = float((z - clean).abs().max())
            if error > 1e-4:
                raise RuntimeError(f"Identity intervention changed logits: {error}")
            metrics["identity_max_abs_error"] = error
        output.append(metrics)
    return {"baseline": baseline, "interventions": output}


def _patches(wrapper, encoded, example, pair_lookup, positions):
    clean = wrapper.forward(encoded, 3)
    baseline = token_metrics(clean, encoded.target)
    with BankCapture(wrapper) as own:
        wrapper.forward(encoded, 3)
    experiments = []
    # Exact identity check proves that capture and retrieval input patching align.
    for p in (2, 3):
        with BankPatch(wrapper, own.banks[p], p, positions) as patch:
            z = wrapper.forward(encoded, 3)
        error = float((z - clean).abs().max())
        if error > 1e-4 or patch.hits != wrapper.end - wrapper.start:
            raise RuntimeError(f"Self bank patch parity failed at pass {p}: {error}")
        experiments.append(
            dict(
                name=f"self_patch_p{p}",
                identity_max_abs_error=error,
                **token_metrics(z, encoded.target),
            )
        )
    for drop in (False, True):
        with BankPatch(wrapper, own.banks[3], 2, positions, drop_block2=drop) as patch:
            z = wrapper.forward(encoded, 2, validate_answer_boundary=False)
        experiments.append(
            dict(
                name="skip_p3_to_p2" + ("_zero_block2" if drop else ""),
                donor_pass=3,
                recipient_pass=2,
                recipient_total_passes=2,
                positions=positions,
                **token_metrics(z, encoded.target),
            )
        )
    result = {
        "baseline": baseline,
        "native_t2": token_metrics(wrapper.forward(encoded, 2), encoded.target),
        "patches": experiments,
        "pair_status": "no_pair",
    }
    if example.pair_id:
        donor = pair_lookup.get(example.pair_id)
        if donor is None:
            result["pair_status"] = "donor_missing"
            return result
        try:
            source = wrapper.encode(donor)
        except InvalidExample as exc:
            result["pair_status"] = f"donor_excluded: {exc}"
            return result
        if positions == "all" and source.prompt_tokens != encoded.prompt_tokens:
            raise ValueError(
                "All-position pair patch requires equal token counts; use final or revise the pair"
            )
        with BankCapture(wrapper) as capture:
            donor_logits = wrapper.forward(source, 3)
        result["pair_status"] = "ok"
        result["donor_id"] = donor.id
        result["donor_native"] = token_metrics(donor_logits, source.target)
        # Original IDs make token alignment reviewable for all-position patching.
        result["donor_token_ids"] = source.inputs["input_ids"][0].tolist()
        result["recipient_token_ids"] = encoded.inputs["input_ids"][0].tolist()
        for p in (2, 3):
            with BankPatch(wrapper, capture.banks[p], p, positions) as patch:
                z = wrapper.forward(encoded, 3, validate_answer_boundary=False)
            metrics = token_metrics(z, encoded.target, {"donor_answer": source.target})
            result["patches"].append(
                dict(
                    name=f"pair_bank_p{p}",
                    donor_pass=p,
                    recipient_pass=p,
                    positions=positions,
                    **metrics,
                )
            )
    return result


def _smoke(wrapper, encoded, config):
    result = _screen(wrapper, encoded, config["screen"])
    gates, _ = _gate_readout(wrapper, encoded, 3)
    coda = run_coda(wrapper, encoded, config["coda"])
    result.update(
        gate_count=len(gates["gates"]),
        routing_count=len(gates["routing"]),
        gate_example=gates["gates"][:1],
        routing_example=gates["routing"][:1],
        coda=coda,
        rendered_prompt=encoded.rendered,
        prompt_ids=encoded.inputs["input_ids"][0].tolist(),
    )
    # Smoke uses a small but consequential selection including no-op and bank patch parity.
    result["intervention_checks"] = _intervene(wrapper, encoded, config["interventions"], None)
    result["bank_checks"] = _patches(
        wrapper, encoded, Example("smoke", "smoke", "", ""), {}, "final"
    )
    return result


def execute(args, config):
    if not 0 <= args.rank < args.world_size:
        raise ValueError("rank must be in [0, world-size)")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_grad_enabled(False)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.passes is not None:
        if args.passes < 1:
            raise ValueError("passes must be positive")
        config["screen"]["passes"] = sorted({1, 2, 3, args.passes})
        config["coda"].update(passes=args.passes, visits=None)
        config["interventions"]["passes"] = args.passes
    if args.model_id:
        config["model"]["id"] = args.model_id
    rows = selected_rows(args.input, args.stage)
    if not rows:
        raise ValueError("No selected examples; check the input/cohort filter")
    if any(r.get("answer_scoring") == "first-token-only" for r in rows) and args.stage != "screen":
        # Full targets remain usable for exploratory screening, but strict causal
        # cohorts require semantically verifiable answers.
        raise ValueError("Mechanistic cohorts must use single-token targets; use MC formatting")
    wrapper = ModelWrapper.load(config["model"])
    cuda_devices = sorted(
        {parameter.device.index for parameter in wrapper.model.parameters() if parameter.is_cuda}
    )
    provenance = wrapper.provenance
    root = Path(args.output)
    code_hash = digest({p.name: file_digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    signature = digest(
        {
            "config": config,
            "input": file_digest(args.input),
            "code": code_hash,
            "means": file_digest(args.means) if args.means else None,
            "pairs": file_digest(args.pairs) if args.pairs else None,
            "model_revision": provenance["resolved_revision"],
            "software": {
                k: provenance.get(k)
                for k in ("torch", "transformers", "transformers_source", "python", "packages")
            },
        }
    )
    means = None
    if args.means:
        payload = torch.load(args.means, map_location="cpu", weights_only=True)
        if (
            payload["model"] != config["model"]["id"]
            or payload["revision"] != provenance["resolved_revision"]
        ):
            raise ValueError("Control means came from a different model/revision")
        if payload["model_settings"] != config["model"]:
            raise ValueError("Control mean model/prompt configuration differs")
        means = payload["means"]
    pair_lookup = {e.id: e for e in load_examples(args.pairs)} if args.pairs else {}
    journal = Journal(root, args.stage, args.rank, args.world_size, signature, args.resume)
    write_json(root / args.stage / f"rank-{args.rank:05d}.provenance.json", provenance)
    try:
        assigned = rows[args.rank :: args.world_size]
        for row in assigned:
            if row["id"] in journal.done:
                continue
            start = time.monotonic()
            example = Example(**row["example"])
            result = {
                "id": example.id,
                "example": example.to_dict(),
                "cohort": row.get("cohort"),
                "annotations": row.get("annotations", []),
                "matched_to": row.get("matched_to"),
                "model": config["model"]["id"],
                "status": "ok",
            }
            try:
                encoded = wrapper.encode(example)
                result.update(
                    prompt_tokens=encoded.prompt_tokens,
                    target_id=encoded.target,
                    bridge_token_id=encoded.bridge,
                    bridge_scoring="first-token-only",
                    rendered_prompt_hash=digest(encoded.rendered),
                )
                if args.stage == "screen":
                    result.update(_screen(wrapper, encoded, config["screen"]))
                elif args.stage == "smoke":
                    result.update(_smoke(wrapper, encoded, config))
                elif args.stage == "coda":
                    result.update(run_coda(wrapper, encoded, config["coda"]))
                elif args.stage in {"gates", "means"}:
                    readout, vectors = _gate_readout(
                        wrapper, encoded, config["interventions"]["passes"], args.stage == "means"
                    )
                    result.update(readout)
                    if args.stage == "means":
                        directory = root / "means" / "vectors"
                        directory.mkdir(parents=True, exist_ok=True)
                        name = digest(example.id) + ".pt"
                        tmp = directory / (name + ".tmp")
                        torch.save(vectors, tmp)
                        tmp.replace(directory / name)
                        result["vector_file"] = name
                elif args.stage == "interventions":
                    result.update(_intervene(wrapper, encoded, config["interventions"], means))
                elif args.stage == "patches":
                    result.update(
                        _patches(
                            wrapper,
                            encoded,
                            example,
                            pair_lookup,
                            config["interventions"]["positions"],
                        )
                    )
                else:
                    raise ValueError(f"Unknown stage {args.stage}")
            except InvalidExample as exc:
                result.update(status="excluded", reason=str(exc))
            result["seconds"] = time.monotonic() - start
            if cuda_devices:
                result["profiled_cuda_devices"] = cuda_devices
                result["peak_allocated_gib"] = [
                    torch.cuda.max_memory_allocated(i) / 2**30 for i in cuda_devices
                ]
                for i in cuda_devices:
                    torch.cuda.reset_peak_memory_stats(i)
            journal.append(result)
            print(
                json.dumps(
                    {
                        "rank": args.rank,
                        "id": example.id,
                        "stage": args.stage,
                        "status": result["status"],
                        "seconds": round(result["seconds"], 2),
                    }
                ),
                flush=True,
            )
    finally:
        journal.close()


def aggregate_means(root, rows, config):
    folder = Path(root) / "means"
    total, count = {}, 0
    ids = []
    for row in rows:
        if row["status"] != "ok":
            continue
        if row["cohort"] != "Loop-Invariant":
            raise ValueError("Mean calibration must contain only Loop-Invariant controls")
        vectors = torch.load(
            folder / "vectors" / row["vector_file"], map_location="cpu", weights_only=True
        )
        if count and set(vectors) != set(total):
            raise ValueError("Calibration pass/layer/channel coverage differs")
        for key, value in vectors.items():
            total[key] = (
                total.get(key, torch.zeros_like(value, dtype=torch.float64)) + value.double()
            )
        ids.append(row["id"])
        count += 1
    if count == 0:
        raise ValueError("No usable invariant controls")
    provenance = json.loads(next(folder.glob("rank-*.provenance.json")).read_text())
    payload = {
        "model": provenance["model"],
        "revision": provenance["resolved_revision"],
        "model_settings": config["model"],
        "control_ids": ids,
        "count": count,
        "means": {key: (value / count).float() for key, value in total.items()},
    }
    tmp = folder / "control_means.pt.tmp"
    torch.save(payload, tmp)
    tmp.replace(folder / "control_means.pt")
