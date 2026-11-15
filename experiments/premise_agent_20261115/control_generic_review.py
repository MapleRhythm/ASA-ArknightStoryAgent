"""Cached native draft + one generic review, to quantify the extra-call confound."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from asa_arknight_story_agent.narrative_client import NarrativeClient
from evaluate import native_messages

REVIEW = ("请复核给定初稿的正确性、完整性及证据支持情况。初稿不是额外证据。"
          "可保留、修正或撤回初稿，只使用原始证据，仍按原grounded_action_exx_v1结构输出完整JSON。")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--native-run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--endpoint',default='https://open.bigmodel.cn/api/coding/paas/v4/chat/completions')
    p.add_argument('--model',default='glm-5.3')
    a=p.parse_args()
    key=os.environ.get('BIGMODEL_API_KEY')
    if not key:p.error('Set BIGMODEL_API_KEY')
    prior=json.loads((a.native_run/'plan.json').read_text(encoding='utf-8'))
    data_sha=hashlib.sha256(a.data.read_bytes()).hexdigest()
    if data_sha!=prior['data_sha256'] or a.model!=prior['model']:
        p.error('Cached first stage has different data or model')
    rows=[json.loads(x) for x in a.data.read_text(encoding='utf-8').splitlines() if x.strip()]
    cases=[]
    for i in prior['indices']:
        cached=json.loads((a.native_run/f'item_{i:02d}.json').read_text(encoding='utf-8'))
        row=rows[i-1]
        if cached['id']!=row['id'] or 'error' in cached['arms']['baseline']:
            p.error('Invalid cached native draft')
        cases.append((i,row,cached['arms']['baseline']))
    a.out.mkdir(parents=True,exist_ok=False)
    plan=dict(started_utc=datetime.now(timezone.utc).isoformat(),data_sha256=data_sha,
        native_plan_sha256=hashlib.sha256((a.native_run/'plan.json').read_bytes()).hexdigest(),
        model=a.model,indices=prior['indices'],review_instruction=REVIEW,max_tokens_per_call=3072,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        first_stage_reused_without_rebilling=True,planned_calls_per_pipeline=2,
        new_calls_per_item=1,QA_accuracy_measured=False,
        panel='reused_assistant_probe_control_not_independent_blind_test',training_performed=False)
    (a.out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')

    def run(case):
        i,row,cached=case
        client=NarrativeClient(a.endpoint,a.model,key,max_tokens=3072)
        def audit(value):
            with (a.out/f'api_calls_{i:02d}.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(value,ensure_ascii=False)+'\n')
        client.audit_sink=audit
        messages=native_messages(row['prompt'])
        messages[0]['content']+='\n'+REVIEW
        messages[-1]['content']+='\n待复核初稿：\n'+json.dumps(cached['output'],ensure_ascii=False)
        result=dict(index=i,id=row['id'],cached_native=cached)
        try:
            output=client.complete(messages)
            if output.get('next_action') not in ['answer_directly','retrieve_more','abstain']:
                raise ValueError('Invalid native action')
            result['generic_review']=dict(output=output,receipts=client.receipts)
        except Exception as e:
            result['generic_review']=dict(error=f'{type(e).__name__}: {e}',receipts=client.receipts)
        (a.out/f'item_{i:02d}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'index':i,'error':result['generic_review'].get('error')}),flush=True)
        return result

    values=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(run,c) for c in cases]):values.append(future.result())
    new=[s for v in values for s in v['generic_review']['receipts']]
    old=[s for v in values for s in v['cached_native']['receipts']]
    summary=dict(items=len(values),errors=sum('error' in v['generic_review'] for v in values),
        new_model_calls=len(new),effective_pipeline_model_calls=len(old)+len(new),
        new_model_seconds=sum(s['elapsed_seconds'] for s in new),
        effective_pipeline_model_seconds=sum(s['elapsed_seconds'] for s in old+new),
        effective_pipeline_tokens=sum((s.get('usage') or {}).get('total_tokens',0) for s in old+new),
        QA_accuracy_measured=False)
    (a.out/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
