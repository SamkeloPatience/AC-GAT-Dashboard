import pandas as pd

from src.agent import (
    run_agent_v3,
    preexisting,
    score_events,
)


COVERAGE_LEVELS = [1.0, 0.75, 0.5, 0.25, 0.1]


def compare_sensor_coverage(
    series,
    model,
    agent_data,
    pipe_pipe,
    policies,
    policy_name="B",
):
    """
    Evaluate the same scenario across all five sensor
    coverage levels using the original AC-GAT model
    and coverage-specific control-agent policies.
    """

    rows = []

    known_leaks = preexisting(series)

    for coverage in COVERAGE_LEVELS:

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

        dispatches = [
            event
            for event in events
            if event["kind"] == "DISPATCH"
        ]

        delays = results["delays_h"]
        errors = results["errors_m"]

        rows.append(
            {
                "Coverage": f"{coverage * 100:g}%",
                "Coverage Value": coverage,
                "Active Sensors": int(
                    agent_data["level_masks"][coverage].sum()
                ),
                "New Leaks": results["n_leaks"],
                "Dispatches": len(dispatches),
                "True Positives": tp,
                "False Positives": fp,
                "False Negatives": fn,
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1,
                "Mean Detection Delay (h)": (
                    sum(delays) / len(delays)
                    if delays
                    else None
                ),
                "Mean Localisation Error (m)": (
                    sum(errors) / len(errors)
                    if errors
                    else None
                ),
                "Sensor Rules": results["n_sensor_rules"],
                "Abstentions": results["n_abstain"],
            }
        )

    return pd.DataFrame(rows)
