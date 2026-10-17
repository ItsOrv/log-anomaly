"""loganomaly evaluate FILE — fit on clean logs, score logs with planted faults."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .inject import inject, label_windows
from .model import TrainConfig, reconstruction_error, threshold_from_quantile, train
from .templates import mine_templates
from .windows import WindowSpec, vectorise


def read_lines(path: str) -> list[str]:
    with open(path, encoding="utf-8", errors="replace") as handle:
        return [line for line in handle.read().splitlines() if line.strip()]


def cmd_templates(args) -> int:
    lines = read_lines(args.path)
    index = mine_templates(lines, min_count=args.min_count, max_templates=args.max_templates)
    covered = sum(index.counts[t] for t in index.templates)

    print(f"{len(lines):,} lines")
    print(f"{len(index.counts):,} distinct templates")
    print(f"{index.size} kept, covering {covered / len(lines):.1%} of lines\n")
    for template in index.templates[: args.show]:
        print(f"{index.counts[template]:8,}  {template[:110]}")
    return 0


def cmd_evaluate(args) -> int:
    lines = read_lines(args.path)
    split = int(len(lines) * args.train_fraction)
    train_lines, test_lines = lines[:split], lines[split:]
    print(f"{len(train_lines):,} lines to fit, {len(test_lines):,} to score", flush=True)

    index = mine_templates(train_lines, min_count=args.min_count)
    spec = WindowSpec(size=args.window, stride=args.stride)
    print(f"{index.size} templates tracked", flush=True)

    x_train = vectorise(train_lines, index, spec)
    model, _ = train(x_train, TrainConfig(seed=args.seed))

    train_errors = reconstruction_error(model, x_train)
    threshold = threshold_from_quantile(train_errors, args.quantile)

    result = inject(test_lines, seed=args.seed, count=args.injections)
    x_test = vectorise(result.lines, index, spec)
    labels = np.array(label_windows(len(x_test), result.injections, spec.size, spec.stride))
    errors = reconstruction_error(model, x_test)

    flagged = errors > threshold
    caught = {}
    for injection in result.injections:
        window_labels = np.array(
            label_windows(len(x_test), [injection], spec.size, spec.stride), dtype=bool
        )
        caught.setdefault(injection.kind, []).append(bool((flagged & window_labels).any()))

    true_positive = int((flagged & (labels == 1)).sum())
    false_positive = int((flagged & (labels == 0)).sum())
    clean_windows = int((labels == 0).sum())

    # Threshold-free first: how well does the score rank injected windows above
    # clean ones, independent of where anyone draws the line.
    order = np.argsort(errors)[::-1]
    top_k = order[: int(labels.sum())]

    # The last column is the share of lines whose template is new. If that
    # alone ranks as well as the model, the model is not earning its keep.
    unknown_rate = x_test[:, -1]

    report = {
        "average_precision": round(float(average_precision_score(labels, errors)), 3),
        "roc_auc": round(float(roc_auc_score(labels, errors)), 3),
        "baseline_unknown_rate": {
            "average_precision": round(float(average_precision_score(labels, unknown_rate)), 3),
            "roc_auc": round(float(roc_auc_score(labels, unknown_rate)), 3),
        },
        "base_rate": round(float(labels.mean()), 4),
        "precision_at_n_injected": round(float(labels[top_k].mean()), 3),
        "windows_scored": len(x_test),
        "windows_touching_an_injection": int(labels.sum()),
        "threshold_quantile": args.quantile,
        "flagged": int(flagged.sum()),
        "recall_on_injected_windows": round(true_positive / max(int(labels.sum()), 1), 3),
        "false_alarm_rate_on_clean_windows": round(false_positive / max(clean_windows, 1), 4),
        "detected_by_kind": {
            kind: f"{sum(values)}/{len(values)}" for kind, values in sorted(caught.items())
        },
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="loganomaly", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("templates", help="show what the log collapses to")
    p.add_argument("path")
    p.add_argument("--min-count", type=int, default=5)
    p.add_argument("--max-templates", type=int, default=500)
    p.add_argument("--show", type=int, default=15)
    p.set_defaults(func=cmd_templates)

    p = sub.add_parser("evaluate", help="fit on clean logs, score logs with planted faults")
    p.add_argument("path")
    p.add_argument("--train-fraction", type=float, default=0.6)
    p.add_argument("--window", type=int, default=200)
    p.add_argument("--stride", type=int, default=100)
    p.add_argument("--min-count", type=int, default=5)
    p.add_argument("--quantile", type=float, default=0.99)
    p.add_argument("--injections", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
