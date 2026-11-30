import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GateState:
    cooldown: int = 0
    streak: int = 0
    trials: int = 0
    delta_high_sum: int = 0
    ewma_loss: float | None = None


def load_groups(paths, hot_only=False):
    groups = defaultdict(list)
    for path in paths:
        document = json.loads(path.read_text())
        if document["mode"] != "splice":
            raise ValueError(f"{path}: expected splice mode")
        if document.get("no_gain_cooldown", 0) != 0:
            raise ValueError(f"{path}: replay requires an unmodified default route")
        if document.get("immature_trial_interval", 0) != 0:
            raise ValueError(f"{path}: replay requires default immature exploration")
        for dataset, result in document["results"].items():
            for wave in result["waves"]:
                if hot_only and not wave["wave"].startswith("hot-"):
                    continue
                events = [
                    event
                    for event in wave.get("feedback_trace", [])
                    if event["verified"]
                ]
                if any(event["cooled"] for event in events):
                    raise ValueError(f"{path}: trace contains cooled routing decisions")
                groups[(path.stem, dataset, wave["wave"])].extend(events)
    if not groups:
        raise ValueError("No verified feedback trace events found")
    return groups


def simulate(events, args):
    states = defaultdict(GateState)
    totals = Counter()
    for event in events:
        key = (event["req_id"], event["source"])
        state = states[key]
        replaced = event["replaced"]
        blocked = replaced and state.cooldown > 0
        simulated_replaced = replaced and not blocked
        totals["verified"] += 1
        totals["actual_accepted"] += event["accepted"]
        totals["suffix_trials"] += replaced
        if blocked:
            low = -event["delta_high"]
            high = -event["delta_low"]
            totals["blocked"] += 1
            totals[f"blocked_source_{event['source']}"] += 1
            totals["native_delta_low"] += low
            totals["native_delta_high"] += high
            if low > 0:
                totals["beneficial_blocks"] += 1
            elif high < 0:
                totals["harmful_blocks"] += 1
            else:
                totals["uncertain_blocks"] += 1

        if state.cooldown > 0:
            state.cooldown -= 1
            if state.cooldown == 0:
                totals["cooldown_expired"] += 1
            continue
        if not simulated_replaced or not event["prefix_accepted"]:
            continue

        accepted = event["accepted"]
        if args.policy == "two_zero":
            if accepted == event["prefix_len"]:
                totals["no_gain_trials"] += 1
                state.streak += 1
                if state.streak >= args.streak_threshold:
                    state.streak = 0
                    state.cooldown = args.cooldown_rounds
                    totals["cooldown_entered"] += 1
            else:
                state.streak = 0
            continue
        if args.policy == "two_worse":
            if event["delta_high"] < 0:
                state.streak += 1
                if state.streak >= args.streak_threshold:
                    state.streak = 0
                    state.cooldown = args.cooldown_rounds
                    totals["cooldown_entered"] += 1
            else:
                state.streak = 0
            continue
        if args.policy == "cumulative_worse":
            state.trials += 1
            state.delta_high_sum += event["delta_high"]
            if (
                state.trials >= args.min_trials
                and state.delta_high_sum < -args.loss_threshold
            ):
                state.cooldown = args.cooldown_rounds
                state.trials = 0
                state.delta_high_sum = 0
                totals["cooldown_entered"] += 1
            continue

        loss = event["native_expected"] - accepted
        state.trials += 1
        if state.ewma_loss is None:
            state.ewma_loss = loss
        else:
            alpha = args.ewma_alpha
            state.ewma_loss = alpha * loss + (1 - alpha) * state.ewma_loss
        if state.trials >= args.min_trials and state.ewma_loss > args.loss_threshold:
            state.cooldown = args.cooldown_rounds
            state.trials = 0
            state.ewma_loss = None
            totals["cooldown_entered"] += 1

    for key in (
        "verified",
        "actual_accepted",
        "suffix_trials",
        "blocked",
        "blocked_source_0",
        "blocked_source_1",
        "native_delta_low",
        "native_delta_high",
        "beneficial_blocks",
        "harmful_blocks",
        "uncertain_blocks",
        "cooldown_expired",
        "no_gain_trials",
        "cooldown_entered",
    ):
        totals[key] += 0
    return totals


def diagnose(events):
    grouped = defaultdict(list)
    for event in events:
        if event["replaced"]:
            grouped[(event["req_id"], event["source"])].append(event)
    rows = []
    for (req_id, source), trials in grouped.items():
        zero_streak = max_zero_streak = 0
        row = Counter(req_id=req_id, source=source)
        for event in trials:
            row["trials"] += 1
            row["accepted_sum"] += event["accepted"]
            row["accepted_tail_sum"] += event["accepted_tail"]
            row["tail_capacity_sum"] += event["width"] - event["prefix_len"]
            row["native_expected_sum"] += event["native_expected"]
            if not event["prefix_accepted"]:
                row["prefix_rejections"] += 1
                continue
            if event["accepted_tail"] == 0:
                row["zero_gain_trials"] += 1
                zero_streak += 1
                max_zero_streak = max(max_zero_streak, zero_streak)
            else:
                zero_streak = 0
            if event["delta_high"] < 0:
                row["definitely_worse_trials"] += 1
            elif event["delta_low"] > 0:
                row["definitely_better_trials"] += 1
            else:
                row["uncertain_trials"] += 1
        split = (len(trials) + 1) // 2
        halves = (trials[:split], trials[split:])
        for name, part in zip(("first", "second"), halves, strict=True):
            row[f"{name}_trials"] = len(part)
            row[f"{name}_accepted_tail_sum"] = sum(
                event["accepted_tail"] for event in part
            )
        row["max_zero_streak"] = max_zero_streak
        for key in (
            "trials",
            "accepted_sum",
            "accepted_tail_sum",
            "tail_capacity_sum",
            "native_expected_sum",
            "prefix_rejections",
            "zero_gain_trials",
            "definitely_worse_trials",
            "definitely_better_trials",
            "uncertain_trials",
        ):
            row[key] += 0
        rows.append(dict(row))
    return rows


def aggregate(rows, keys):
    grouped = defaultdict(Counter)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].update(
            {key: value for key, value in row.items() if isinstance(value, int | float)}
        )
    return [
        dict(zip(keys, key, strict=True)) | dict(values)
        for key, values in grouped.items()
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument(
        "--policy",
        choices=["two_zero", "two_worse", "cumulative_worse", "ewma_loss"],
        required=True,
    )
    parser.add_argument("--cooldown-rounds", type=int, default=2)
    parser.add_argument("--streak-threshold", type=int, default=2)
    parser.add_argument("--min-trials", type=int, default=4)
    parser.add_argument("--ewma-alpha", type=float, default=0.25)
    parser.add_argument("--loss-threshold", type=float, default=0.0)
    parser.add_argument("--hot-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cooldown_rounds <= 0 or args.min_trials <= 0 or args.streak_threshold <= 0:
        parser.error(
            "cooldown rounds, streak threshold and minimum trials must be positive"
        )
    if not 0 < args.ewma_alpha <= 1:
        parser.error("EWMA alpha must be in (0, 1]")

    groups = load_groups(args.inputs, args.hot_only)
    rows = []
    request_diagnostics = []
    for (trace, dataset, wave), events in sorted(groups.items()):
        totals = simulate(events, args)
        rows.append({"trace": trace, "dataset": dataset, "wave": wave} | dict(totals))
        for diagnostic in diagnose(events):
            request_diagnostics.append(
                {"trace": trace, "dataset": dataset, "wave": wave} | diagnostic
            )
    summary = aggregate(rows, ["trace", "dataset"])
    dataset_totals = aggregate(rows, ["dataset"])
    result = {
        "policy": args.policy,
        "parameters": {
            "cooldown_rounds": args.cooldown_rounds,
            "streak_threshold": args.streak_threshold,
            "min_trials": args.min_trials,
            "ewma_alpha": args.ewma_alpha,
            "loss_threshold": args.loss_threshold,
            "hot_only": args.hot_only,
        },
        "groups": rows,
        "summary": summary,
        "dataset_totals": dataset_totals,
        "request_diagnostics": request_diagnostics,
    }
    print(
        "trace | dataset | suffix trials | blocked | native delta low/high | useful/harmful/uncertain"
    )
    for row in summary:
        print(
            f"{row['trace']} | {row['dataset']} | {row['suffix_trials']} | "
            f"{row['blocked']} | {row['native_delta_low']}/{row['native_delta_high']} | "
            f"{row['beneficial_blocks']}/{row['harmful_blocks']}/{row['uncertain_blocks']}"
        )
    print("DATASET TOTALS")
    for row in dataset_totals:
        print(
            f"{row['dataset']}: blocked={row['blocked']}, "
            f"accepted_delta=[{row['native_delta_low']}, {row['native_delta_high']}], "
            f"actual_accepted={row['actual_accepted']}"
        )
    if args.output:
        args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
