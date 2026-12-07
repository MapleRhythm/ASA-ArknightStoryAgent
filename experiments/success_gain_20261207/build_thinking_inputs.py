"""Render native messages using the checkpoint's official reasoning template."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from jinja2 import Environment

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data',type=Path,required=True)
    a.add_argument('--chat-template',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--reasoning-effort',choices=['low','medium','xhigh'],default='low')
    args=a.parse_args()
    template=Environment(autoescape=False).from_string(args.chat_template.read_text(encoding='utf-8'))
    def fail(message):raise ValueError(message)
    rows=[]
    for line in args.data.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        row=json.loads(line); original=row['prompt']
        parts=re.findall(r'<\|im_start\|>(system|user)\n(.*?)<\|im_end\|>\n',original,re.S)
        if [role for role,_ in parts]!=['system','user']:raise ValueError('Unexpected message layout')
        messages=[dict(role=role,content=content) for role,content in parts]
        row['prompt']=template.render(messages=messages,tools=None,enable_thinking=True,
            reasoning_effort=args.reasoning_effort,add_generation_prompt=True,raise_exception=fail)
        assert row['prompt'].endswith('<|im_start|>assistant\n<think>\n')
        assert all(d['text'] in row['prompt'] for d in row['documents'])
        row.update(source_prompt_sha256=hashlib.sha256(original.encode()).hexdigest(),
            prompt_variant='official_thinking_'+args.reasoning_effort+'01')
        rows.append(row)
    with args.out.open('x',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    args.out.with_suffix('.manifest.json').write_text(json.dumps(dict(
        items=len(rows),labels_used_in_transform=False,reasoning_effort=args.reasoning_effort,
        official_template_sha256=hashlib.sha256(args.chat_template.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        data_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest()),indent=2),encoding='utf-8')

if __name__=='__main__':main()
