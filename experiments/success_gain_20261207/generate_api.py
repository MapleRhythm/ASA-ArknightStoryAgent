"""CPU-only hosted reader evaluation using the same complete evidence and contract."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from asa_arknight_story_agent.narrative_client import NarrativeClient

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--endpoint',default='https://open.bigmodel.cn/api/coding/paas/v4/chat/completions')
    a.add_argument('--model',default='glm-5.3')
    a.add_argument('--max-tokens',type=int,default=3072)
    a.add_argument('--workers',type=int,default=3)
    a.add_argument('--thinking',action='store_true')
    args=a.parse_args()
    key=os.environ.get('BIGMODEL_API_KEY')
    if not key:a.error('BIGMODEL_API_KEY required')
    rows=list(map(json.loads,args.data.read_text(encoding='utf-8').splitlines()))
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate IDs')
    messages=[]
    for row in rows:
        parts=re.findall(r'<\|im_start\|>(system|user)\n(.*?)<\|im_end\|>\n',row['prompt'],re.S)
        if [r for r,_ in parts]!=['system','user']:raise ValueError('Unexpected native prompt')
        msg=[dict(role=r,content=c) for r,c in parts]
        if row.get('truncated') or not all(d['text'] in msg[1]['content'] for d in row['documents']):
            raise ValueError('Missing full evidence')
        messages.append(msg)
    args.out.mkdir(parents=True,exist_ok=False)
    plan=dict(started_utc=datetime.now(timezone.utc).isoformat(),data_sha256=sha(args.data),
      endpoint=args.endpoint,model=args.model,max_tokens=args.max_tokens,workers=args.workers,
      thinking=args.thinking,temperature=0,script_sha256=sha(Path(__file__)),
      complete_original_evidence=True,labels_sent_to_reader=False,cpu_api_mode=True,
      model_change=True,training_performed=False,
      messages_sha256=[hashlib.sha256(json.dumps(m,ensure_ascii=False,sort_keys=True).encode()).hexdigest() for m in messages])
    (args.out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    def generate(pair):
        index,row=pair
        client=NarrativeClient(args.endpoint,args.model,key,timeout=240,max_tokens=args.max_tokens,thinking=args.thinking)
        audits=[]
        def audit(value):
            audits.append(value)
            (args.out/f'api_{index:03}.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        client.audit_sink=audit
        start=time.monotonic()
        record=dict(id=row['id'],index=index,question=row['question'],
          prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest(),prefix_tokens=0)
        try:
            parsed=client.complete(messages[index-1])
            response=audits[-1]['response'];choice=response['choices'][0]
            record.update(raw_text=choice['message']['content'],parsed=parsed,valid_json=True,
              finish_reason=choice['finish_reason'],prompt_tokens=response.get('usage',{}).get('prompt_tokens'),
              completion_tokens=response.get('usage',{}).get('completion_tokens'))
        except Exception as exc:
            record.update(raw_text=None,parsed=None,valid_json=False,finish_reason='error',
              error_type=type(exc).__name__,error=str(exc))
        record.update(elapsed_seconds=round(time.monotonic()-start,3),receipts=client.receipts)
        (args.out/f'item_{index:03}.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(dict(index=index,valid_json=record['valid_json'],seconds=record['elapsed_seconds'])),flush=True)
        return record
    with ThreadPoolExecutor(args.workers) as pool:
        outputs=list(pool.map(generate,enumerate(rows,1)))
    with (args.out/'generated.jsonl').open('x',encoding='utf-8') as stream:
        for output in outputs:stream.write(json.dumps(output,ensure_ascii=False)+'\n')
    receipt=dict(completed=True,items=len(outputs),valid_json=sum(x['valid_json'] for x in outputs),
      output_sha256=sha(args.out/'generated.jsonl'),cpu_api_mode=True,model=args.model,training_performed=False)
    (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
