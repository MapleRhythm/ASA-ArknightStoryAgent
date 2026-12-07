"""Fresh full-source review of drafted labels; never receives reader predictions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from asa_arknight_story_agent.narrative_client import NarrativeClient
from build_question_panels import KINDS, TRAIN_KINDS, WHY_KINDS, validate

SYSTEM = """你只核对题目草稿、参考答案及标签是否由完整原文支持，不评价任何待测模型。
草稿可能有错误，不具有事实权威。以全部20段原文为准，不使用外部剧情知识。
逐题检查说话人/被转述者、施事受事、别名、阶段、否定和猜测强度，检查必要答案点是否真正
回答问题，避免强制包含无关细节。合理的明确标注推断可以成立，不能只因没有一句直述就判缺证。
缺属性或前提题尤其检查：其他段落或同一场景上下文是否其实已能回答，姓名是否可通过上下文
辨认。原文未提某个词不能自动推出事件不存在。只说明当前证据边界。
参考原生JSON必须覆盖必要要点，包括明确缺少的属性。与题目无关的扩展不能成为必答点。
引用必须逐字连续出现在对应E编号中。若引用错位、拼接、漏字或改标点，需给出正确原文。
保留合理原题。若标签实质错误，可修订参考与必要点；若缺证题实际可答或有无法消除的
歧义，可在同一类型内换成该场景真正缺少的具体属性，并明确记录原因。

只输出JSON对象
{"case_reviews":[{"case_index":1,"status":"pass|revised|needs_main_review",
 "issues":["具体问题及原文依据"],"replacement":null}]}。
每题恰好一项。pass时replacement为null；revised时replacement为完整同结构案例对象，
包括kind、question、reference_answer、required_points、forbidden_errors、support、reference_output。
不得修改kind。若无法可靠修订，写needs_main_review并指出具体不确定点，replacement可为null。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--drafts", type=Path, required=True)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=["evaluation", "training_pairs", "why_pairs"], default="evaluation")
    parser.add_argument("--model", default="glm-5.3")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    key = os.environ.get("BIGMODEL_API_KEY")
    if not key:
        parser.error("Set BIGMODEL_API_KEY")
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))
    indices = [int(value) for value in args.indices.split(",")]
    if len(set(indices)) != len(indices) or any(index < 1 or index > len(scenes) for index in indices):
        parser.error("Invalid indices")
    kinds = {"training_pairs": TRAIN_KINDS, "why_pairs": WHY_KINDS, "evaluation": KINDS}[args.profile]
    args.out.mkdir(parents=True, exist_ok=False)
    plan = dict(model=args.model, indices=indices, system_prompt=SYSTEM, profile=args.profile,
                scenes_sha256=hashlib.sha256(args.scenes.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                reader_outputs_used=False, independent_human_gold=False)
    (args.out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    def review(index):
        scene = scenes[index - 1]
        draft_path = args.drafts / f"scene_{index:02d}.json"
        draft = json.loads(draft_path.read_text(encoding="utf-8"))
        cases = draft["cases"]
        client = NarrativeClient("https://open.bigmodel.cn/api/coding/paas/v4/chat/completions",
                                 args.model, key, max_tokens=10000, timeout=240)

        def audit(record):
            with (args.out / f"api_{index:02d}.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

        client.audit_sink = audit
        result = dict(index=index, story=scene["story"],
                      original_draft_sha256=hashlib.sha256(draft_path.read_bytes()).hexdigest())
        try:
            payload = dict(documents=[{**document, "evidence_id": f"E{i}"}
                                      for i, document in enumerate(scene["documents"], 1)],
                           untrusted_draft_cases=cases)
            value = client.complete([dict(role="system", content=SYSTEM),
                                     dict(role="user", content=json.dumps(payload, ensure_ascii=False))])
            result["review"] = value
            entries = value.get("case_reviews")
            if not isinstance(entries, list) or len(entries) != len(cases):
                raise ValueError("Review must cover every case exactly once")
            revised = json.loads(json.dumps(cases))
            seen = set()
            for entry in entries:
                number = entry.get("case_index")
                if type(number) is not int or not 1 <= number <= len(cases) or number in seen:
                    raise ValueError("Invalid or duplicate reviewed case index")
                seen.add(number)
                if entry.get("status") not in {"pass", "revised", "needs_main_review"}:
                    raise ValueError("Invalid review status")
                if entry.get("status") == "revised":
                    replacement = entry.get("replacement")
                    if not isinstance(replacement, dict) or replacement.get("kind") != cases[number - 1]["kind"]:
                        raise ValueError("Replacement is incomplete or changes the frozen case type")
                    revised[number - 1] = replacement
            result["revised_cases"] = revised
            result["structural_errors"] = validate({"cases": revised}, scene["documents"], kinds)
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["receipts"] = client.receipts
        result["main_agent_review_pending"] = True
        (args.out / f"scene_{index:02d}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(dict(index=index, error=result.get("error"),
                              structural_errors=len(result.get("structural_errors", [])))), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(review, indices))
    summary = dict(scenes=len(results), errors=sum("error" in result for result in results),
                   main_agent_review_pending=True, independent_human_gold=False)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
