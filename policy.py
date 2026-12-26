"""Small, offline action model. Its four outputs are tool names, not free-form text."""

import math
import re

ACTIONS = ("read_log", "search_runbooks", "handoff", "restart_job")


def features(view):
    words = sorted(set(re.findall(r"[a-z0-9]+", view["log"].lower())))
    return ["bias", f"log={bool(words)}", f"searched={view['searched']}",
            f"reads_left={view['reads_left']}", f"hits={bool(view['hits'])}",
            *["word=" + word for word in words]]


def logits(weights, active):
    return {name: sum(weights[name].get(key, 0.0) for key in active) for name in ACTIONS}


def nudge(weights, name, active, amount):
    for key in active:
        weights[name][key] = weights[name].get(key, 0.0) + amount


def fit_sft(samples, epochs=24, rate=0.06):
    """Minimize cross-entropy against expert next actions with SGD."""
    weights = {name: {} for name in ACTIONS}
    for _ in range(epochs):
        for view, chosen, _ in samples:
            active = features(view)
            scores = logits(weights, active)
            maximum = max(scores.values())
            exponentials = {k: math.exp(v - maximum) for k, v in scores.items()}
            total = sum(exponentials.values())
            for name in ACTIONS:
                nudge(weights, name, active, rate * ((name == chosen) - exponentials[name] / total))
    return weights


def fit_dpo(samples, reference, epochs=12, rate=0.025, beta=0.5):
    """Optimize preferred vs rejected actions against frozen SFT reference log-odds."""
    weights = {name: values.copy() for name, values in reference.items()}
    for _ in range(epochs):
        for view, chosen, rejected in samples:
            active = features(view)
            now = logits(weights, active)
            ref = logits(reference, active)
            margin = (now[chosen] - now[rejected]) - (ref[chosen] - ref[rejected])
            amount = rate * beta / (1.0 + math.exp(min(60, beta * margin)))
            nudge(weights, chosen, active, amount)
            nudge(weights, rejected, active, -amount)
    return weights


def predict(weights, view):
    scores = logits(weights, features(view))
    return max(scores, key=scores.get)
