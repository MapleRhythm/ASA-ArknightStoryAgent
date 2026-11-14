"""Paired development pilot; action agreement is NOT answer correctness."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from asa_arknight_story_agent.narrative_agent import Evidence, NarrativeAgent  # noqa: E402
from asa_arknight_story_agent.narrative_client import NarrativeClient  # noqa: E402


def native_messages(prompt):
    return [dict(role=m[1], content=m[2]) for m in re.finditer(
        r"<\|im_start\|>(system|user)\n(.*?)<\|im_end\|>", prompt, re.S)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--indices", required=True, help="Explicit 1-based indices, e.g. 1,4,13,43")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://open.bigmodel.cn/api/coding/paas/v4/chat/completions")
    parser.add_argument("--model", default="glm-5.3")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--panel", choices=["reused_dev46_not_blind_test", "assistant_reviewed_new_family_probe"],
                        default="reused_dev46_not_blind_test")
    args = parser.parse_args(argv)
    key = os.environ.get("BIGMODEL_API_KEY", "")
    if not key:
        parser.error("Set BIGMODEL_API_KEY in the environment")
    indices = [int(x) for x in args.indices.split(",")]
    rows = [json.loads(x) for x in args.data.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(set(indices)) != len(indices) or any(i < 1 or i > len(rows) for i in indices):
        parser.error("Invalid or duplicate indices")
    args.out.mkdir(parents=True, exist_ok=False)
    plan = dict(started_utc=datetime.now(timezone.utc).isoformat(), model=args.model,
                data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), indices=indices,
                ids=[rows[i-1]["id"] for i in indices], input_truncation=False,
                panel=args.panel, semantic_gold=("historical_teacher_not_human_gold"
                    if args.panel == "reused_dev46_not_blind_test" else "assistant_authored_not_human_gold"),
                estimand="action_family_agreement_and_runtime_integrity_not_QA_accuracy",
                candidate="premise_assessment_then_model_role_review", baseline="unchanged_native_prompt",
                workers=args.workers, max_output_tokens_per_call=3072, training_performed=False)
    plan["code_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__).resolve(), ROOT/'src/asa_arknight_story_agent/narrative_agent.py',
                  ROOT/'src/asa_arknight_story_agent/narrative_client.py']}
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    def run(index):
        row = rows[index-1]
        target = json.loads(row["target"])
        expected = "answer" if target["next_action"] == "answer_directly" else "nonanswer"
        result = dict(index=index, id=row["id"], expected_action=target["next_action"], arms={})
        for arm in (["baseline", "agent"] if index % 2 else ["agent", "baseline"]):
            client = NarrativeClient(args.endpoint, args.model, key)
            def audit(record):
                with (args.out / f"api_calls_{index:02d}_{arm}.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            client.audit_sink = audit
            try:
                if arm == "baseline":
                    output = client.complete(native_messages(row["prompt"]))
                    action = output.get("next_action")
                    if action not in ("answer_directly", "retrieve_more", "abstain"):
                        raise ValueError("Baseline did not return a native action")
                    family = "answer" if action == "answer_directly" else "nonanswer"
                else:
                    docs = [Evidence(d["document_id"], d["text"]) for d in row["documents"]]
                    output = NarrativeAgent(client).ask(row["question"], docs)
                    action = output["action"]
                    family = "answer" if action == "answer" else "nonanswer"
                value = dict(output=output, action_family=family,
                             historical_action_family_agreement=family == expected, receipts=client.receipts)
            except Exception as exc:
                value = dict(error=f"{type(exc).__name__}: {exc}", receipts=client.receipts)
            result["arms"][arm] = value
            print(json.dumps(dict(index=index, arm=arm, error=value.get("error"),
                                  action_family=value.get("action_family"))), flush=True)
        (args.out / f"item_{index:02d}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, i) for i in indices]
        for future in as_completed(futures):
            results.append(future.result())
    metrics = dict(panel=plan["panel"], QA_accuracy_measured=False, arms={})
    for arm in ["baseline", "agent"]:
        predictions = [r["arms"][arm] for r in results]
        metrics["arms"][arm] = dict(items=len(predictions), errors=sum("error" in p for p in predictions),
            action_family_matches=sum(p.get("historical_action_family_agreement", False) for p in predictions),
            model_calls=sum(len(p["receipts"]) for p in predictions),
            model_seconds=sum(s["elapsed_seconds"] for p in predictions for s in p["receipts"]))
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
