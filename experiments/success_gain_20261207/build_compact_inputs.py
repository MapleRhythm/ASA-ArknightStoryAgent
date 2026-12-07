"""Build a fixed answer-focused prompt, retaining every full source passage."""
import argparse
import hashlib
import json
from pathlib import Path

INSTRUCTION = """请直接写出能交给提问者的简洁答案，不要罗列检索所得。逐个回答问题中的各个子问；每条supported_fact只放回答一个子问所必需的主干信息，把同一答案点的解释合并，答完即止，不追加人物介绍、剧情前后经过、旁证清单或重复结论。事实条数由实际子问决定，不用凑条数。若问题把人物、因果或已经发生的事情说错，先明确纠正再答；若所问的属性或经过原文没有交代，就明确写未交代，不用相关剧情填空。每条只列确实支持该答案点的E编号，推测保留推测口吻。只输出原有JSON字段。"""

def transform(row):
    value=dict(row)
    original=row['prompt']
    marker='<|im_end|>\n<|im_start|>assistant\n'
    if original.count(marker)!=1:
        raise ValueError('Unrecognized reader template')
    value['prompt']=original.replace(marker,'\n回答要求：'+INSTRUCTION+marker,1)
    value['source_prompt_sha256']=hashlib.sha256(original.encode()).hexdigest()
    value['prompt_variant']='compact_answer_tail01'
    if not all(d['text'] in value['prompt'] for d in row['documents']):
        raise ValueError('A full passage was lost')
    return value

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    rows=[transform(json.loads(line)) for line in args.data.read_text(encoding='utf-8').splitlines() if line.strip()]
    with args.out.open('x',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    args.out.with_suffix('.manifest.json').write_text(json.dumps(dict(instruction=INSTRUCTION,
        variant='compact_answer_tail01',labels_used_in_transform=False,items=len(rows),
        source_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        data_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest()),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
