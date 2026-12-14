"""Archive comparisons use only the standard library."""


def compare(actual, expected):
    for key, value in expected.items():
        if key in ("ppo", "cem"):
            for metric, x in value.items():
                if actual[key][metric] != x:
                    raise ValueError(f"{key}.{metric}: {actual[key][metric]} != {x}")
        elif actual[key] != value:
            raise ValueError(f"{key}: {actual[key]} != {value}")
    if actual["cem"]["pvband"] > 1.025 * actual["ppo"]["pvband"]:
        raise ValueError("Output violates per-layout PV cap")
    if (
        actual["new_evals"] > actual["budget"]
        or actual["total_calls"] != actual["ppo_calls"] + actual["new_evals"] + 2
    ):
        raise ValueError("Inconsistent forward accounting")
