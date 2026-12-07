"""Prepare complete draft panels for source review with recorded structural repairs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from build_question_panels import KINDS, TRAIN_KINDS, WHY_KINDS, validate


def whitespace_span(text: str, quote: str):
    indices = [index for index, char in enumerate(text) if not char.isspace()]
    normalized = "".join(text[index] for index in indices)
    needle = "".join(char for char in quote if not char.isspace())
    if not needle:
        return None
    first = normalized.find(needle)
    if first < 0 or normalized.find(needle, first + 1) >= 0:
        return None
    start, end = indices[first], indices[first + len(needle) - 1] + 1
    return text[start:end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--drafts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=["evaluation", "training_pairs", "why_pairs"], default="evaluation")
    args = parser.parse_args()
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))
    kinds = {"training_pairs": TRAIN_KINDS, "why_pairs": WHY_KINDS, "evaluation": KINDS}[args.profile]
    case_count = sum(kinds.values())
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for index, scene in enumerate(scenes, 1):
        path = args.drafts / f"scene_{index:02d}.json"
        if not path.exists():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        output = raw.get("draft")
        if output is None:
            outputs = [attempt["output"] for attempt in raw["attempts"] if "output" in attempt]
            if not outputs:
                continue
            output = outputs[-1]
        output = json.loads(json.dumps(output))
        repairs = []
        if len(output.get("cases", [])) > case_count and Counter(
            case.get("kind") for case in output["cases"][:case_count]
        ) == kinds:
            repairs.append(dict(kind="retain_first_cases_in_frozen_type_allocation",
                                extra_cases=output["cases"][case_count:]))
            output["cases"] = output["cases"][:case_count]
        documents = {f"E{i}": document["text"] for i, document in enumerate(scene["documents"], 1)}
        for case_index, case in enumerate(output.get("cases", []), 1):
            for reference in case.get("support", []):
                eid, quote = reference.get("evidence_id"), reference.get("quote")
                if eid not in documents or not isinstance(quote, str) or quote in documents[eid]:
                    continue
                span = whitespace_span(documents[eid], quote)
                if span is not None:
                    repairs.append(dict(kind="restore_original_whitespace", case_index=case_index,
                                        old=dict(reference), new=dict(evidence_id=eid, quote=span)))
                    reference["quote"] = span
                    continue
                matches = [key for key, text in documents.items() if quote in text]
                if len(matches) == 1:
                    repairs.append(dict(kind="unique_exact_quote_source_reanchor", case_index=case_index,
                                        old=dict(reference), new=dict(evidence_id=matches[0], quote=quote)))
                    reference["evidence_id"] = matches[0]
        errors = validate(output, scene["documents"], kinds)
        result = dict(index=index, story=scene["story"], partition=scene["partition"],
                      draft_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), cases=output.get("cases", []),
                      structural_repairs=repairs, structural_errors=errors,
                      main_agent_source_review_complete=False, ready_for_evaluation=False)
        (args.out / f"scene_{index:02d}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(dict(index=index, errors=len(errors), repairs=len(repairs)))
    (args.out / "preparation_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(dict(prepared=len(results), unresolved_scenes=sum(value["errors"] > 0 for value in results),
                          structural_repairs=sum(value["repairs"] for value in results))))


if __name__ == "__main__":
    main()
