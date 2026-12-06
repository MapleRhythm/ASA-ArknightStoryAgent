"""Prepare an optional local second pass using questions, full source and untrusted draft facts only."""
import argparse
import hashlib
import json
from pathlib import Path

REVIEW = """这是草稿修订任务。draft_facts是不可信的待审答案，并不具有事实权威。先重新阅读全部原文，再判断草稿是否真正回答了问题。保留正确核心，纠正角色、施受、否定、未遂、阶段、推测与事实的混淆；仅删除错误或无关的扩写，补齐问题明确要求而草稿遗漏的部分。不能因某一处扩写错误就否定整题，也不能因草稿出现某说法就认定其成立。按原有output_schema直接输出最终答案JSON，不输出审阅过程。"""

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--drafts", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    rows = [json.loads(x) for x in args.data.read_text(encoding="utf-8").splitlines() if x.strip()]
    drafts = {x["id"]:x for x in map(json.loads, args.drafts.read_text(encoding="utf-8").splitlines())}
    for row in rows:
        draft = drafts.get(row["id"])
        if draft is None:
            raise ValueError("Missing draft; cannot silently drop an example")
        if draft["prompt_sha256"] != hashlib.sha256(row["prompt"].encode()).hexdigest():
            raise ValueError("Draft was generated under a different prompt")
        facts = (draft.get("parsed") or {}).get("supported_facts", [])
        original = row["prompt"]
        row["prompt"] = original.replace("<|im_end|>\n<|im_start|>user\n",
            "\n"+REVIEW+"<|im_end|>\n<|im_start|>user\n", 1)
        marker = "\nevidence:\n"
        if row["prompt"].count(marker) != 1:
            raise ValueError("Ambiguous evidence boundary")
        row["prompt"] = row["prompt"].replace(marker,
            "\ndraft_facts: "+json.dumps(facts, ensure_ascii=False)+marker, 1)
        assert all(d["text"] in row["prompt"] for d in row["documents"])
        row["source_prompt_sha256"] = hashlib.sha256(original.encode()).hexdigest()
        row["prompt_variant"] = "local_second_pass_draft_facts01"
        row["draft_reason_passed"] = False
    with args.out.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    args.out.with_suffix(".manifest.json").write_text(json.dumps(dict(
        source_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        draft_sha256=hashlib.sha256(args.drafts.read_bytes()).hexdigest(),
        data_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(), instruction=REVIEW,
        items=len(rows), reference_labels_used_in_transform=False, draft_reason_passed=False,
        experimentally_verified=False), ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
