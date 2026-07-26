"""
Agent Harness — Run Budget & Loop Guard
A stateless HTTP endpoint that decides continue/halt given a token budget
and the ordered step history of an agent run.
"""

import re
from flask import Flask, request, jsonify

app = Flask(__name__)

BUDGET_TOKENS = 42000
TRACE_ID_FIELD = "request_id"


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------

def _normalize_whitespace(s: str) -> str:
    """Collapse internal whitespace runs to a single space and strip ends,
    so whitespace-only differences inside string values don't affect equality."""
    return re.sub(r"\s+", " ", s).strip()


def canonicalize(value):
    """Recursively canonicalize a JSON-like value:
    - dict keys sorted, and any key literally named `request_id` dropped
      (at any depth, since it's a tracing id that never affects the action)
    - strings whitespace-normalized
    - lists canonicalized element-wise (order preserved: order is meaningful)
    - other scalars returned as-is
    """
    if isinstance(value, dict):
        items = []
        for k in sorted(value.keys()):
            if k == TRACE_ID_FIELD:
                continue
            items.append((k, canonicalize(value[k])))
        return tuple(items)
    if isinstance(value, list):
        return tuple(canonicalize(v) for v in value)
    if isinstance(value, str):
        return _normalize_whitespace(value)
    return value


def step_identity(step):
    """A hashable, comparable identity for a step: (tool, canonicalized args)."""
    return (step.get("tool"), canonicalize(step.get("args", {})))


# ---------------------------------------------------------------------------
# Policy engine
# ---------------------------------------------------------------------------

def evaluate(budget_tokens, steps):
    # ---- Budget check (exact accounting) ----
    total_tokens = sum(int(s.get("tokens_used", 0)) for s in steps)
    budget_exceeded = total_tokens >= budget_tokens

    # ---- Loop check 1: same tool, functionally identical args, 3+ in a row ----
    run_length = 0
    run_repeat_halt = False
    if steps:
        last_identity = step_identity(steps[-1])
        run_length = 1
        for s in reversed(steps[:-1]):
            if step_identity(s) == last_identity:
                run_length += 1
            else:
                break
        if run_length >= 3:
            run_repeat_halt = True

    # ---- Loop check 2: 2-step alternating cycle A,B,A,B,A,B over trailing steps ----
    cycle_halt = False
    cycle_window = 0
    if len(steps) >= 6:
        tail = steps[-6:]
        ids = [step_identity(s) for s in tail]
        a, b = ids[0], ids[1]
        if a != b and ids == [a, b, a, b, a, b]:
            cycle_halt = True
            cycle_window = 6

    # Also check longer trailing windows (8, 10, ...) in case the cycle extends
    # further back than 6 — not required to detect it, since 6 already suffices,
    # but keeps behavior consistent/monotonic for longer alternating runs.
    if not cycle_halt:
        max_check = len(steps) - (len(steps) % 2)
        for window in range(6, max_check + 1, 2):
            if window > len(steps):
                break
            tail = steps[-window:]
            ids = [step_identity(s) for s in tail]
            a, b = ids[0], ids[1]
            if a != b and all(
                ids[i] == (a if i % 2 == 0 else b) for i in range(window)
            ):
                cycle_halt = True
                cycle_window = window
                break

    # ---- Decide ----
    if run_repeat_halt:
        return {
            "decision": "halt",
            "reason": (
                f"Same tool called {run_length} times in a row with "
                f"functionally identical arguments (repeated-call loop)."
            ),
        }

    if cycle_halt:
        return {
            "decision": "halt",
            "reason": (
                f"Trailing {cycle_window} steps show a 2-step alternating "
                f"cycle (A, B, A, B, ...) with no distinguishing progress."
            ),
        }

    if budget_exceeded:
        return {
            "decision": "halt",
            "reason": (
                f"Cumulative tokens_used ({total_tokens}) has reached the "
                f"budget ({budget_tokens})."
            ),
        }

    remaining = budget_tokens - total_tokens
    return {
        "decision": "continue",
        "reason": (
            f"No loop detected and {remaining} tokens remain of the "
            f"{budget_tokens} budget."
        ),
    }


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

@app.route("/check", methods=["POST"])
def check():
    try:
        body = request.get_json(force=True, silent=False)
        if not isinstance(body, dict):
            raise ValueError("Body must be a JSON object")

        budget_tokens = body.get("budget_tokens", BUDGET_TOKENS)
        steps = body.get("steps", [])
        if not isinstance(steps, list):
            raise ValueError("`steps` must be a list")

        result = evaluate(int(budget_tokens), steps)
        return jsonify(result), 200
    except Exception as e:
        # Fail safe: malformed input halts the run rather than looping forever.
        return jsonify({
            "decision": "halt",
            "reason": f"Malformed request, halting for safety: {e}",
        }), 200


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
