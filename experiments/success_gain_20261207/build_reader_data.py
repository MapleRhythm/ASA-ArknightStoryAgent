"""Freeze explicitly selected, source-reviewed scenes in the historical reader contract."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from build_question_panels import validate, KINDS, TRAIN_KINDS, WHY_KINDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--native-template", type=Path, required=True)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=["evaluation", "training_pairs", "why_pairs"], default="evaluation")
    args = parser.parse_args()
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))
    indices = [int(value) for value in args.indices.split(",")]
    if len(set(indices)) != len(indices) or any(index < 1 or index > len(scenes) for index in indices):
        parser.error("Invalid scene indices")
    template = json.loads(args.native_template.read_text(encoding="utf-8").splitlines()[0])
    system = re.search(r"<\|im_start\|>system\n(.*?)<\|im_end\|>", template["prompt"], re.S).group(1)
    schema = "output_schema:" + template["prompt"].split("output_schema:", 1)[1].split("<|im_end|>", 1)[0]
    suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    rows, review_hashes = [], {}
    for index in indices:
        scene = scenes[index - 1]
        path = args.reviews / f"scene_{index:02d}.json"
        review = json.loads(path.read_text(encoding="utf-8"))
        ready_key = "ready_for_training" if args.profile != "evaluation" else "ready_for_evaluation"
        if not review.get("main_agent_source_review_complete") or not review.get(ready_key):
            raise ValueError(f"Scene {index} still needs source review")
        if review["structural_errors"]:
            raise ValueError(f"Scene {index} still has structural errors")
        review_hashes[str(index)] = hashlib.sha256(path.read_bytes()).hexdigest()
        documents = scene["documents"]
        errors = validate({"cases": review["cases"]}, documents,
                          {"training_pairs": TRAIN_KINDS, "why_pairs": WHY_KINDS, "evaluation": KINDS}[args.profile])
        if errors:
            raise ValueError(f"Scene {index} review validation failed: {errors}")
        if len(documents) != 20 or len({document["document_id"] for document in documents}) != 20:
            raise ValueError("Require twenty complete, distinct document IDs")
        evidence = "\n".join(f"[E{i}]\n{document['text']}" for i, document in enumerate(documents, 1))
        for case_index, case in enumerate(review["cases"], 1):
            question = case["question"]
            user = (
                "task: grounded_action_generation\n"
                f"question: {question}\n"
                'hypothesis: {"query_type":"reasoning","expected_answer_type":"剧情解释"}\n'
                f"round: 2/2\nevidence:\n{evidence}\n{schema}"
            )
            prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n{suffix}"
            namespace = "asa-20261207-why" if args.profile == "why_pairs" else "asa-20261207"
            row_id = hashlib.sha256(f"{namespace}|{scene['story']}|{case_index}|{question}".encode()).hexdigest()[:24]
            rows.append(dict(
                id=row_id, question=question, prompt=prompt, documents=documents,
                target=json.dumps(case["reference_output"], ensure_ascii=False, separators=(",", ":")),
                round="2/2", evidence_count=20, truncated=False,
                partition=scene["partition"], scene_index=index, case_index=case_index,
                story_id=scene["story"], primary_source_family=(scene["family"] if args.profile == "evaluation" else scene["source_families"][0]),
                source_families=(scene["evidence_source_families"] if args.profile == "evaluation" else scene["source_families"]), kind=case["kind"],
                reference_answer=case["reference_answer"], required_points=case["required_points"],
                forbidden_errors=case["forbidden_errors"], reference_support=case["support"],
                label_author=review.get("label_author", "GLM_draft_main_agent_source_review_not_human_gold"),
                label_review_scope=review.get("review_scope", "main_agent_full_source_review"),
            ))
    with args.out.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = dict(
        scene_indices=indices, items=len(rows), ids=[row["id"] for row in rows],
        data_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
        native_template_sha256=hashlib.sha256(args.native_template.read_bytes()).hexdigest(),
        review_sha256=review_hashes, reference_labels_sent_to_reader=False,
    )
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(dict(items=len(rows), data_sha256=manifest["data_sha256"])))


if __name__ == "__main__":
    main()
