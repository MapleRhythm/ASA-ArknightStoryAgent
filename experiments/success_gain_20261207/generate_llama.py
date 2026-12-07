"""Sequential full-evidence native JSON generation against an isolated llama.cpp server."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, build_opener, ProxyHandler

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data',type=Path,required=True)
    a.add_argument('--indices',required=True)
    a.add_argument('--identity',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--endpoint',default='http://127.0.0.1:18768/completion')
    a.add_argument('--max-tokens',type=int,default=1024)
    a.add_argument('--thinking-output',action='store_true')
    args=a.parse_args()
    rows=[json.loads(line) for line in args.data.read_text(encoding='utf-8').splitlines() if line.strip()]
    indices=[int(x) for x in args.indices.split(',')]
    if len(set(indices))!=len(indices) or any(i<1 or i>len(rows) for i in indices):a.error('Invalid indices')
    identity=json.loads(args.identity.read_text(encoding='utf-8'))
    if not identity.get('model_integrity_verified') or not identity.get('server_ready'):a.error('Verified server identity required')
    args.out.mkdir(parents=True,exist_ok=False)
    settings=dict(n_predict=args.max_tokens,cache_prompt=False,temperature=0.0,top_k=1,top_p=1.0,min_p=0.0,
        repeat_penalty=1.0,frequency_penalty=0.0,presence_penalty=0.0,seed=20261207,return_tokens=True,
        stream=False,n_keep=0,id_slot=0)
    plan=dict(started_utc=datetime.now(timezone.utc).isoformat(),data_sha256=sha(args.data),
        server_identity=identity,identity_sha256=sha(args.identity),indices=indices,settings=settings,
        no_input_truncation=True,script_sha256=sha(Path(__file__)),training_performed=False,
        thinking_output=args.thinking_output)
    (args.out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    generated=[]
    opener=build_opener(ProxyHandler({}))
    with (args.out/'generated.jsonl').open('x',encoding='utf-8') as stream:
        for index in indices:
            row=rows[index-1]
            if row.get('truncated') or not all(d['text'] in row['prompt'] for d in row['documents']):
                raise ValueError('Missing full evidence')
            if args.thinking_output and not row['prompt'].endswith('<|im_start|>assistant\n<think>\n'):
                raise ValueError('Thinking output requires the declared open-thinking prompt')
            request=Request(args.endpoint,data=json.dumps(dict(settings,prompt=row['prompt']),ensure_ascii=False).encode(),
                            headers={'Content-Type':'application/json'})
            started=time.monotonic()
            with opener.open(request,timeout=600) as response:value=json.load(response)
            raw=value.get('content')
            if not isinstance(raw,str):raise ValueError('Server returned no text')
            final_text=(raw.split('</think>',1)[1].strip() if '</think>' in raw else '') if args.thinking_output else raw
            try:parsed=json.loads(final_text)
            except ValueError:parsed=None
            stop_type=value.get('stop_type')
            limit=value.get('stopped_limit',False) or stop_type=='limit'
            stopped=value.get('stopped_eos',False) or value.get('stopped_word',False) or stop_type in ('eos','word')
            finish='length' if limit else ('stop' if stopped else 'unknown')
            truncated=bool(value.get('truncated',False))
            record=dict(id=row['id'],index=index,question=row['question'],raw_text=raw,parsed=parsed,
                valid_json=isinstance(parsed,dict) and not truncated,finish_reason=finish,
                prompt_sha256=hashlib.sha256(row['prompt'].encode()).hexdigest(),
                token_ids=value.get('tokens'),elapsed_seconds=round(time.monotonic()-started,3),
                prompt_tokens=value.get('tokens_evaluated'),completion_tokens=value.get('tokens_predicted'),
                prefix_tokens=0,server_input_truncated=truncated,server_response=value)
            if args.thinking_output:
                record.update(final_text=final_text,thinking_closed='</think>' in raw)
            stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();generated.append(record)
            print(json.dumps(dict(index=index,valid_json=record['valid_json'],finish_reason=finish,
                                  seconds=record['elapsed_seconds'],timings=value.get('timings'))),flush=True)
    receipt=dict(completed=True,items=len(generated),valid_json=sum(r['valid_json'] for r in generated),
        truncated_outputs=sum(r['finish_reason']=='length' for r in generated),
        unknown_finish_reasons=sum(r['finish_reason']=='unknown' for r in generated),
        input_truncations=sum(r['server_input_truncated'] for r in generated),
        output_sha256=sha(args.out/'generated.jsonl'),model_sha256=identity['model_sha256'],training_performed=False)
    (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
