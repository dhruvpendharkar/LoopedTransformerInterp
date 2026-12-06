from __future__ import annotations

import argparse
from pathlib import Path

from .io import read_jsonl, write_json, write_jsonl

STAGES = ("smoke", "screen", "coda", "gates", "means", "interventions", "patches")


def load_config(path, model_id=None):
    import yaml

    config = yaml.safe_load(Path(path).read_text())
    if model_id:
        config["model"]["id"] = model_id
    return config


def _common(parser):
    parser.add_argument("--config", default="configs/eval_tasks.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-id")


def parser():
    root = argparse.ArgumentParser(description="Inkling latent-refinement experiments")
    sub = root.add_subparsers(dest="command", required=True)
    data = sub.add_parser("generate", help="Generate synthetic candidate prompts")
    data.add_argument("--count", type=int, default=4000)
    data.add_argument("--seed", type=int, default=42)
    data.add_argument("--answer-format", choices=("choice", "direct"), default="choice")
    data.add_argument("--output", required=True)
    imp = sub.add_parser(
        "import-data", help="Convert benchmark records using explicit source adapters"
    )
    imp.add_argument("--source", choices=("gpqa", "mmlu_pro", "bbh", "musique"), required=True)
    source = imp.add_mutually_exclusive_group(required=True)
    source.add_argument("--local-jsonl")
    source.add_argument(
        "--dataset", help="Hugging Face dataset ID; access/licenses remain with the user"
    )
    imp.add_argument("--subset")
    imp.add_argument("--split", default="test")
    imp.add_argument("--limit", type=int, default=1000)
    imp.add_argument("--output", required=True)
    combine = sub.add_parser(
        "combine", help="Combine normalized example files, rejecting duplicate IDs"
    )
    combine.add_argument("inputs", nargs="+")
    combine.add_argument("--output", required=True)
    sample = sub.add_parser(
        "sample", help="Reproducible parity/smoke sample of normalized examples"
    )
    sample.add_argument("--input", required=True)
    sample.add_argument("--output", required=True)
    sample.add_argument("--count", type=int, default=100)
    sample.add_argument("--seed", type=int, default=42)
    for command in ("run", "launch"):
        p = sub.add_parser(
            command,
            help="Run a worker" if command == "run" else "Launch disjoint GPU groups on one node",
        )
        p.add_argument("stage", choices=STAGES)
        _common(p)
        p.add_argument("--means", help="Control-mean .pt file for mean-message intervention")
        p.add_argument(
            "--pairs", help="Full normalized candidate file containing minimal-pair donors"
        )
        p.add_argument("--resume", action="store_true")
        p.add_argument(
            "--passes", type=int, help="Extra screen pass or override mechanistic pass count"
        )
        if command == "run":
            p.add_argument("--rank", type=int, default=0)
            p.add_argument("--world-size", type=int, default=1)
        else:
            p.add_argument("--gpus-per-worker", type=int, default=2)
            p.add_argument("--nodes", type=int, default=1)
            p.add_argument("--node-rank", type=int, default=0)
            p.add_argument("--cpu-threads", type=int, default=4)
    finalize = sub.add_parser(
        "finalize", help="Validate all shards, merge, and build cohorts/control means"
    )
    finalize.add_argument("stage", choices=STAGES)
    _common(finalize)
    report = sub.add_parser(
        "analyze", help="Create tables, figures, and prompt-level bootstrap estimates"
    )
    report.add_argument("--run", required=True)
    report.add_argument("--output", required=True)
    report.add_argument("--seed", type=int, default=42)
    parity = sub.add_parser(
        "parity", help="Compare BF16 and external native-precision screen records"
    )
    parity.add_argument("--bf16", required=True)
    parity.add_argument("--reference", required=True)
    parity.add_argument("--output", required=True)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "generate":
        from .datasets import generate_synthetic

        write_jsonl(
            args.output,
            (e.to_dict() for e in generate_synthetic(args.count, args.seed, args.answer_format)),
        )
    elif args.command == "import-data":
        from .datasets import adapt_record

        if args.limit < 1:
            raise ValueError("limit must be positive")
        if args.local_jsonl:
            source = read_jsonl(args.local_jsonl)
        else:
            from datasets import load_dataset

            source = load_dataset(args.dataset, args.subset, split=args.split, streaming=True)
        records = []
        for index, row in enumerate(source):
            converted = adapt_record(row, args.source, index)
            if converted is not None:
                records.append(converted.to_dict())
            if len(records) >= args.limit:
                break
        write_jsonl(args.output, records)
    elif args.command == "combine":
        from .datasets import load_examples

        records = [e.to_dict() for path in args.inputs for e in load_examples(path)]
        if len({r["id"] for r in records}) != len(records):
            raise ValueError(
                "Duplicate IDs across candidate files; add source-specific ID prefixes"
            )
        write_jsonl(args.output, records)
    elif args.command == "sample":
        import random

        from .datasets import Example

        records = [r.get("example", r) for r in read_jsonl(args.input)]
        records = random.Random(args.seed).sample(records, min(args.count, len(records)))
        write_jsonl(args.output, [Example(**r).to_dict() for r in records])
    elif args.command == "launch":
        from .cluster import launch

        launch(args)
    elif args.command == "run":
        from .runner import execute

        execute(args, load_config(args.config, args.model_id))
    elif args.command == "finalize":
        from .cohorts import build_cohorts
        from .io import merge_shards
        from .runner import aggregate_means, selected_rows

        config = load_config(args.config, args.model_id)
        ids = [r["id"] for r in selected_rows(args.input, args.stage)]
        rows = merge_shards(args.output, args.stage, ids)
        if args.stage == "screen":
            # Never let exploratory partial-answer screening leak into strict cohorts.
            strict = [r for r in rows if r.get("answer_scoring") == "single-token"]
            cohort, report = build_cohorts(strict, config["screen"])
            write_jsonl(Path(args.output) / "cohorts.jsonl", cohort)
            report["excluded"] = [
                dict(id=r["id"], reason=r.get("reason", "multi-token answer"))
                for r in rows
                if r.get("status") != "ok" or r.get("answer_scoring") != "single-token"
            ]
            write_json(Path(args.output) / "cohort_report.json", report)
        elif args.stage == "means":
            aggregate_means(args.output, rows, config)
        print(f"Merged {len(rows)} records for {args.stage}")
    elif args.command == "analyze":
        from .analysis import analyze

        analyze(args.run, args.output, args.seed)
    elif args.command == "parity":
        from .analysis import precision_parity

        write_json(args.output, precision_parity(args.bf16, args.reference))


if __name__ == "__main__":
    main()
