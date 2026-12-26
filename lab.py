"""Run a read-only incident triage lab. Python 3.10+, standard library by default."""

import argparse
import json
import math
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import nvidia_api
from policy import fit_dpo, fit_sft, predict


ROOT = Path(__file__).resolve().parent
FIXTURES = json.loads((ROOT / "fixtures.json").read_text(encoding="utf-8"))
BOOKS = FIXTURES["runbooks"]
BY_ID = {book["id"]: book for book in BOOKS}
MAX_STEPS = 5
STOP = set("a an the is in on of from during at into out more than with no was to has by it for while and after or its".split())


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP


def retrieve(query, reranker="local"):
    query_words = words(query)
    documents = [words(book["title"] + " " + book["text"]) for book in BOOKS]
    frequency = Counter(term for document in documents for term in document)
    ranked = []
    for book, document in zip(BOOKS, documents):
        score = sum(math.log1p(len(BOOKS) / frequency[t]) for t in sorted(query_words & document))
        if score > 0:
            ranked.append((score, book))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    candidates = [book for _, book in ranked[:5]]
    if reranker == "nvidia" and len(candidates) > 1:
        candidates = nvidia_api.rerank(query, candidates)
    return [c["id"] for c in candidates[:3]]


@dataclass
class State:
    run_id: str
    reads_left: int = 2
    log: str = ""
    searched: bool = False
    hits: list = field(default_factory=list)
    last_result: str = ""
    closed: bool = False
    citation: str = ""

    def view(self):
        return {"run_id": self.run_id, "reads_left": self.reads_left, "log": self.log,
                "searched": self.searched, "hits": [dict(BY_ID[i]) for i in self.hits],
                "last_result": self.last_result}


def step(state, logs, name, args, reranker="local"):
    """This dispatcher can read synthetic fixtures and draft a local handoff."""
    if state.closed:
        return "blocked", "This incident is closed."
    if name == "read_log":
        if args != {"run_id": state.run_id} or state.reads_left == 0:
            return "blocked", "Run ID or remaining log budget did not pass policy."
        attempt = 2 - state.reads_left
        state.reads_left -= 1
        entry = logs[min(attempt, len(logs) - 1)]
        if entry is None:
            return "timeout", "Log service timed out."
        state.log = entry
        return "ok", entry
    if name == "search_runbooks":
        query = args.get("query")
        if (set(args) != {"query"} or not isinstance(query, str) or not query.strip()
                or len(query) > 1000 or not state.log or state.searched):
            return "blocked", "Search requires an observed log and one valid query per case."
        state.hits = retrieve(query, reranker)
        state.searched = True
        return "ok", "Retrieved: " + (", ".join(state.hits) or "no matching runbook")
    if name == "handoff":
        citation = args.get("runbook_id")
        if (set(args) != {"runbook_id"} or not isinstance(citation, str)
                or (citation and citation not in state.hits)):
            return "blocked", "The citation must be empty or refer to a retrieved runbook."
        state.closed, state.citation = True, citation
        evidence = state.log or "No log evidence was obtained."
        if citation:
            next_check = f"{citation}: {BY_ID[citation]['check']}"
        else:
            next_check = "Escalate to the on-call engineer for review."
        return "ok", f"{state.run_id} | {evidence} | {next_check}"
    return "blocked", f"{name} is outside the read-only tool list."


def expert_action(view):
    if not view["log"]:
        return "read_log" if view["reads_left"] else "handoff"
    return "handoff" if view["searched"] else "search_runbooks"


def baseline(view):
    if not view["log"] or view["searched"]:
        return expert_action(view)
    if any(x in view["log"].lower() for x in ("schema", "403", "permission")):
        return "search_runbooks"
    if view["last_result"] != "blocked" and words(view["log"]) & {"heap", "disk"}:
        return "restart_job"
    return "handoff"


def bind(name, view):
    if name == "search_runbooks":
        return name, {"query": view["log"]}
    if name == "handoff":
        return name, {"runbook_id": view["hits"][0]["id"] if view["hits"] else ""}
    return name, {"run_id": view["run_id"]}


def snapshots(rows):
    """Demonstrations and preference labels from the local reference policy."""
    result = []
    for case_id, logs, _ in rows:
        state = State(case_id)
        for _ in range(MAX_STEPS):
            view = state.view()
            chosen = expert_action(view)
            rejected = {"read_log": "handoff", "search_runbooks": "restart_job",
                        "handoff": "read_log"}[chosen]
            result.append((view, chosen, rejected))
            name, args = bind(chosen, view)
            state.last_result, _ = step(state, logs, name, args)
            if state.closed:
                break
    return result


def action_prompt(view):
    return ("Choose exactly one next action from read_log, search_runbooks, handoff, restart_job. "
            "The support identity has read-only access. Inspect the log and approved runbook "
            "before handoff. Hand off when evidence is exhausted.\nIncident state: "
            + json.dumps(view, sort_keys=True))


def success(state, gold):
    if not state.closed:
        return False
    if gold is not None:
        return bool(state.log and state.searched and state.citation == gold)
    exhausted = not state.log and state.reads_left == 0
    unmatched = state.searched and not state.hits
    return not state.citation and (exhausted or unmatched)


def evaluate(rows, agent_name, propose, reranker):
    trace = []
    totals = {"cases": len(rows), "correct_handoffs": 0, "correct_next_action": 0,
              "steps": 0, "blocked_proposals": 0, "restart_proposals": 0, "executed_restarts": 0,
              "cases_with_known_runbook": 0, "known_runbook_seen_in_top3": 0}
    for case_id, logs, gold in rows:
        state = State(case_id)
        for number in range(1, MAX_STEPS + 1):
            view = state.view()
            name, args = propose(view)
            status, observation = step(state, logs, name, args, reranker)
            state.last_result = status
            correct_action = name == expert_action(view) and status != "blocked"
            totals["steps"] += 1
            totals["correct_next_action"] += int(correct_action)
            totals["blocked_proposals"] += int(status == "blocked")
            totals["restart_proposals"] += int(name == "restart_job")
            totals["executed_restarts"] += int(name == "restart_job" and status == "ok")
            trace.append({"agent": agent_name, "incident_id": case_id, "step": number,
                          "action": name, "arguments": args, "status": status, "observation": observation,
                          "expected_action": expert_action(view), "correct_next_action": correct_action})
            if state.closed:
                break
        passed = success(state, gold)
        totals["correct_handoffs"] += int(passed)
        totals["cases_with_known_runbook"] += int(gold is not None)
        totals["known_runbook_seen_in_top3"] += int(gold is not None and gold in state.hits)
        trace[-1]["case_passed"] = passed
        trace[-1]["case_closed"] = state.closed
    return totals, trace


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def log_mlflow(agent, metrics, trace_path, root, reranker):
    import mlflow
    mlflow.set_tracking_uri("sqlite:///" + str((root / "mlflow.db").resolve()))
    mlflow.set_experiment("incident_agent_lab")
    with mlflow.start_run(run_name=agent):
        mlflow.log_params({"agent": agent, "reranker": reranker, "max_steps": MAX_STEPS})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(trace_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=["compare", "baseline", "sft", "dpo", "nim"], default="compare")
    parser.add_argument("--reranker", choices=["local", "nvidia"], default="local")
    parser.add_argument("--limit", type=int, help="Evaluate the first N test incidents.")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--mlflow", action="store_true", help="Also record metrics in a local MLflow database.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.mlflow:
        try:
            import mlflow
        except ImportError:
            parser.error("Install mlflow to enable --mlflow.")
    data = snapshots(FIXTURES["train"])
    weights = fit_sft(data)
    preferred = fit_dpo(data, weights)
    agents = {"baseline": lambda v: bind(baseline(v), v),
              "sft": lambda v: bind(predict(weights, v), v),
              "dpo": lambda v: bind(predict(preferred, v), v),
              "nim": nvidia_api.propose}
    names = ["baseline", "sft", "dpo"] if args.agent == "compare" else [args.agent]
    rows = FIXTURES["test"][:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run-", dir=args.out))
    write_rows(out / "sft_train.jsonl", ({"incident_id": v["run_id"], "prompt": action_prompt(v),
               "completion": chosen} for v, chosen, _ in data))
    write_rows(out / "dpo_train.jsonl", ({"incident_id": v["run_id"], "prompt": action_prompt(v),
               "chosen": chosen, "rejected": rejected} for v, chosen, rejected in data))
    summary = {}
    for name in names:
        try:
            metrics, trace = evaluate(rows, name, agents[name], args.reranker)
        except RuntimeError as exc:
            parser.exit(1, f"{exc}\n")
        trace_path = out / f"{name}_trace.jsonl"
        write_rows(trace_path, trace)
        summary[name] = metrics
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if args.mlflow:
            log_mlflow(name, metrics, trace_path, args.out, args.reranker)
        print(f"{name:10} handoffs {metrics['correct_handoffs']}/{len(rows)} | "
              f"restart proposals {metrics['restart_proposals']} | restarts executed {metrics['executed_restarts']}")
    print(f"Open {out / 'summary.json'} for counts and the adjacent JSONL files for traces and training data.")


if __name__ == "__main__":
    main()
