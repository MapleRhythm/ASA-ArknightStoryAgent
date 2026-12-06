"""Losslessly add a fixed, general role/coverage instruction. No sample labels used."""
import argparse
import hashlib
import json
from pathlib import Path

INSTRUCTION = """回答前先对照问题与原文核对：谁说话、谁实施动作、动作指向谁；转述者不一定是行为人，相邻对白也不能拼接成同一人的行为。保留时间阶段、否定、未遂、条件和猜测强度。题面前提被反驳或无法确立时，应明确纠正或说明缺口。综合多段证据可以回答的问题应完整作答。supported_facts只保留直接回答所问各部分的必要事实，每条引用应支持该事实；不要扩写无关背景。只输出原有JSON格式。"""

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    args = a.parse_args()
    rows = [json.loads(x) for x in args.data.read_text(encoding="utf-8").splitlines() if x.strip()]
    for row in rows:
        original = row["prompt"]
        assert original.count("<|im_end|>\n<|im_start|>user\n") == 1
        row["source_prompt_sha256"] = hashlib.sha256(original.encode()).hexdigest()
        row["prompt"] = original.replace("<|im_end|>\n<|im_start|>user\n",
            "\n" + INSTRUCTION + "<|im_end|>\n<|im_start|>user\n", 1)
        assert all(d["text"] in row["prompt"] for d in row["documents"])
        row["prompt_variant"] = "role_coverage_system01"
    with args.out.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    args.out.with_suffix(".manifest.json").write_text(json.dumps(dict(
        variant="role_coverage_system01", instruction=INSTRUCTION, labels_used_in_transform=False,
        source_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        data_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
        items=len(rows)), ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
