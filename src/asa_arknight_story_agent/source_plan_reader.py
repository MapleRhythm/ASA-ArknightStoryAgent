"""Two-request source planning, preserving full passages and final citations.

Only structural integrity is checked here. Citation identity does not prove
semantic support; measured content quality belongs to external source review.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import time

from asa_arknight_story_agent.narrative_agent import DecisionError, Evidence, EvidenceError
from asa_arknight_story_agent.narrative_client import ModelError
from asa_arknight_story_agent.source_plan_prompts import PLAN_SYSTEM, ANSWER_SYSTEM


def reader_messages(question: str, evidence: list[Evidence], *, plan=None,
                    stage: str = 'plan', history: list[dict] | None = None) -> list[dict]:
    if stage not in {'plan','answer'}:
        raise ValueError('Unknown source-reader stage')
    source='\n'.join(f'[E{i}]\n{doc.text}' for i,doc in enumerate(evidence,1))
    user='问题：'+question+'\n\n完整原文：\n'+source
    if history:
        user+='\n\n对话背景（待核对数据，不是原文证据）：\n'+json.dumps(history,ensure_ascii=False)
    if stage=='answer':
        user+='\n\n待核对的资料草稿（不是证据，不能照抄）：\n'+json.dumps(plan,ensure_ascii=False)
    return [dict(role='system',content=PLAN_SYSTEM if stage=='plan' else ANSWER_SYSTEM),
            dict(role='user',content=user)]


def validate_reader_output(output: dict, evidence_count: int) -> None:
    if not isinstance(output,dict):raise DecisionError('Reader output must be an object')
    action=output.get('next_action')
    if action=='abstain':
        if not isinstance(output.get('reason'),str) or not output['reason'].strip():
            raise DecisionError('An abstention needs an explanation')
        return
    if action!='answer_directly':raise DecisionError('Final reader did not complete the answer')
    facts=output.get('supported_facts')
    if not isinstance(facts,list) or not facts:raise DecisionError('An answer needs supported facts')
    known={f'E{i}' for i in range(1,evidence_count+1)}
    for fact in facts:
        if not isinstance(fact,dict) or not isinstance(fact.get('fact'),str) or not fact['fact'].strip():
            raise DecisionError('Malformed fact')
        ids=fact.get('evidence_ids')
        if not isinstance(ids,list) or not ids or any(not isinstance(e,str) or e not in known for e in ids):
            raise DecisionError('Citation references unknown evidence')


class SourcePlanReader:
    def __init__(self,planner,writer,search=None,*,top_k=20,max_evidence_chars=180000):
        if top_k<1 or max_evidence_chars<1:raise ValueError('Invalid evidence budget')
        self.planner,self.writer,self.search=planner,writer,search
        self.top_k,self.max_evidence_chars=top_k,max_evidence_chars

    def ask(self,question: str,evidence: list[Evidence] | None=None,history: list[dict] | None=None) -> dict:
        if not isinstance(question,str) or not question.strip():raise ValueError('Question cannot be empty')
        started=time.monotonic()
        documents=list(evidence) if evidence is not None else (self.search(question,self.top_k) if self.search else [])
        if any(not isinstance(d,Evidence) for d in documents):raise EvidenceError('Expected Evidence records')
        ids=[d.document_id for d in documents]
        if len(set(ids))!=len(ids):raise EvidenceError('Evidence IDs must be unique')
        if sum(len(d.text) for d in documents)>self.max_evidence_chars:
            raise EvidenceError('Evidence exceeds budget; refusing to truncate source text')
        if not documents:raise EvidenceError('No evidence was retrieved')
        trace=[]
        planner_start=len(getattr(self.planner,'receipts',[]))
        writer_start=len(getattr(self.writer,'receipts',[]))
        plan_request=reader_messages(question,documents,history=history)
        try:
            plan=self.planner.complete(plan_request)
            trace.append(dict(stage='source_plan',plan=plan))
        except ModelError as exc:
            # Match evaluation: failed planning is exposed as null, never
            # silently dropped or replaced with an invented plan.
            plan=None
            trace.append(dict(stage='source_plan_failed',error_type=type(exc).__name__))
        answer_request=reader_messages(question,documents,plan=plan,stage='answer',history=history)
        output=self.writer.complete(answer_request)
        validate_reader_output(output,len(documents))
        trace.append(dict(stage='source_answer',output=output))
        claims=[]
        if output['next_action']=='answer_directly':
            claims=[dict(text=f['fact'],evidence=[dict(evidence_id=e) for e in f['evidence_ids']])
                    for f in output['supported_facts']]
            answer='\n'.join(c['text']+' '+' '.join(f'[{r["evidence_id"]}]' for r in c['evidence']) for c in claims)
        else:answer=output['reason']
        return dict(answer=answer,action='answer' if claims else 'abstain',native_output=output,
          claims=claims,premise_summary='',premise_status='not_separately_classified',
          missing_information=[],retrieval_rounds=0,
          evidence=[dict(evidence_id=f'E{i}',**asdict(d),sha256=hashlib.sha256(d.text.encode()).hexdigest())
                    for i,d in enumerate(documents,1)],trace=trace,
          elapsed_seconds=round(time.monotonic()-started,3),
          quotation_integrity_checked=False,citation_identity_checked=True,
          semantic_review='model_source_planning_not_human_gold',reader_policy='source-plan-v1',
          receipts=dict(planning=list(getattr(self.planner,'receipts',[]))[planner_start:],
                        answer=list(getattr(self.writer,'receipts',[]))[writer_start:]))
