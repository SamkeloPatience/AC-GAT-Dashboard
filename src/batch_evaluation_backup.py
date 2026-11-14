import json
from pathlib import Path

import pandas as pd

from src.preprocessing import load_synthetic
from src.agent import (
    run_agent_v3,
    preexisting,
    score_events,
)


COVERAGE_LEVELS = [1.0, 0.75, 0.5, 0.25, 0.1]


def load_evaluation_scenarios(
    split="test_spatial",
    limit=5,
    data_root=".",
):
    """
    Load scenario filenames from the original dataset splits.
    """

    split_path = Path(data_root) / "dataset" / "splits.json"

    with open(split_path, encoding="utf-8") as f:
        splits = json.load(f)

    if split not in splits:
        raise ValueError(
            f"Unknown split: {split}. "
            f"Available splits: {list(splits.keys())}"
        )

    scenario_names = splits[split]

    if limit is not None:
        scenario_names = scenario_names[:limit]

    return [
        Path(data_root) / "dataset" / "scenarios" / name
        for name in scenario_names
    ]


def evaluate_batch(
    scenario_paths,
    model,
    agent_data,
    pipe_pipe,
    policies,
    policy_name="B",
    coverage_levels=None,
    progress_callback=None,
):
    """
    Evaluate multiple scenarios across sensor coverage levels.

    Returns:
        scenario_results: One row per scenario and coverage.
        aggregate_results: Micro-averaged leak-level performance.
    """

    if coverage_levels is None:
        coverage_levels = COVERAGE_LEVELS

    rows = []

    total_jobs = len(scenario_paths) * len(coverage_levels)
    completed_jobs = 0

    for scenario_path in scenario_paths:

        scenario_path = Path(scenario_path)

        # Load one scenario at a time to limit memory usage.
        series = load_synthetic(str(scenario_path))

        known_leaks = preexisting(series)

        for coverage in coverage_levels:

            policy = policies["gat"][policy_name][str(coverage)]

            events = run_agent_v3(
                series=series,
                level=coverage,
                pol=policy,
                health_rules=True,
                start_known=known_leaks,
                net=model,
                log=False,
                agent_data=agent_data,
            )

            results = score_events(
                series=series,
                events=events,
                pipe_pipe=pipe_pipe,
                hit_radius_m=300.0,
            )

            tp = results["tp"]
            fp = results["fp"]
            fn = results["fn"]

            precision = (
                tp / (tp + fp)
                if tp + fp
                else 0.0
            )

            recall = (
                tp / (tp + fn)
                if tp + fn
                else 0.0
            )

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )

            delays = results["delays_h"]
            errors = results["errors_m"]

            rows.append(
                {
                    "Scenario": scenario_path.name,
                    "Coverage": coverage,
                    "Active Sensors": int(
                        agent_data["level_masks"][coverage].sum()
                    ),
                    "New Leaks": results["n_leaks"],
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "Precision": precision,
                    "Recall": recall,
                    "F1-score": f1,
                    "Delay Sum (h)": sum(delays),
                    "Delay Count": len(delays),
                    "Error Sum (m)": sum(errors),
                    "Error Count": len(errors),
                    "Sensor Rules": results["n_sensor_rules"],
                    "Abstentions": results["n_abstain"],
                }
            )

            completed_jobs += 1

            if progress_callback is not None:
                progress_callback(
                    completed_jobs,
                    total_jobs,
                    scenario_path.name,
                    coverage,
                )

    scenario_results = pd.DataFrame(rows)

    aggregate_rows = []

    for coverage, group in scenario_results.groupby(
        "Coverage",
        sort=False,
    ):

        tp = int(group["TP"].sum())
        fp = int(group["FP"].sum())
        fn = int(group["FN"].sum())

        precision = (
            tp / (tp + fp)
            if tp + fp
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        delay_count = int(group["Delay Count"].sum())
        error_count = int(group["Error Count"].sum())

        aggregate_rows.append(
            {
                "Coverage": f"{coverage * 100:g}%",
                "Coverage Value": coverage,
                "Scenarios": len(group),
                "Active Sensors": int(
                    group["Active Sensors"].iloc[0]
                ),
                "New Leaks": int(group["New Leaks"].sum()),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1,
                "Mean Detection Delay (h)": (
                    group["Delay Sum"].sum() / delay_count
                    if delay_count
                    else None
                ),
                "Mean Localisation Error (m)": (
                    group["Error Sum"].sum() / error_count
                    if error_count
                    else None
                ),
                "Sensor Rules": int(
                    group["Sensor Rules"].sum()
                ),
                "Abstentions": int(
                    group["Abstentions"].sum()
                ),
            }
        )

    aggregate_results = pd.DataFrame(aggregate_rows)

    return scenario_results, aggregate_results


def evaluate_batch_with_checkpoints(
    scenario_paths,
    model,
    agent_data,
    pipe_pipe,
    policies,
    policy_name="B",
    coverage_levels=None,
    checkpoint_path="results/batch_evaluation/checkpoint.csv",
):
    """
    Evaluate scenarios incrementally and resume from a checkpoint.

    Each completed scenario is saved to disk.
    """

    from pathlib import Path

    if coverage_levels is None:
        coverage_levels = COVERAGE_LEVELS

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    expected_coverages = {
        float(level) for level in coverage_levels
    }

    if checkpoint_path.exists():
        existing = pd.read_csv(checkpoint_path)

        required = {"Scenario", "Coverage"}
        if not required.issubset(existing.columns):
            raise ValueError(
                "Checkpoint is missing required columns."
            )

        # A scenario is complete only if every requested
        # coverage level is present exactly once.
        completed = set()

        for name, group in existing.groupby("Scenario"):
            counts = group["Coverage"].value_counts()

            if (
                set(float(x) for x in counts.index)
                == expected_coverages
                and (counts == 1).all()
            ):
                completed.add(name)

        print(
            f"Checkpoint loaded: "
            f"{len(completed)} complete scenarios"
        )

    else:
        existing = pd.DataFrame()
        completed = set()

    scenario_paths = [
        Path(path) for path in scenario_paths
    ]

    remaining = [
        path for path in scenario_paths
        if path.name not in completed
    ]

    print(f"Scenarios remaining: {len(remaining)}")

    for index, path in enumerate(remaining, start=1):

        print(
            f"[{index}/{len(remaining)}] "
            f"Evaluating {path.name}",
            flush=True,
        )

        scenario_results, _ = evaluate_batch(
            scenario_paths=[path],
            model=model,
            agent_data=agent_data,
            pipe_pipe=pipe_pipe,
            policies=policies,
            policy_name=policy_name,
            coverage_levels=coverage_levels,
        )

        # Replace any partial rows for this scenario.
        if not existing.empty:
            existing = existing[
                existing["Scenario"] != path.name
            ]

        existing = pd.concat(
            [existing, scenario_results],
            ignore_index=True,
        )

        # Write safely: replace checkpoint only after
        # the new file has been written successfully.
        temporary_path = checkpoint_path.with_suffix(".tmp")

        existing.to_csv(
            temporary_path,
            index=False,
        )

        temporary_path.replace(checkpoint_path)

        print(
            f"Saved checkpoint: {path.name}",
            flush=True,
        )

    return existing
