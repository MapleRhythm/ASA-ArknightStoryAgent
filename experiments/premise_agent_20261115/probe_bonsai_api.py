"""Single-case, equal-call native/premise-instruction diagnostic; not a QA benchmark."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

PREMISE_INSTRUCTION = ("核对要求：先确认题面中所问的事件、主体与时间范围是否由当前证据建立。"
    "不得用主题相近、但主体或事件不同的事实代替所问内容。若关键前提缺证，应继续检索或说明缺证；"
    "不要根据问题本身编造已经发生的事件。仍只输出原有grounded_action_exx_v1结构，不增加字段。")


def messages_for(prompt, intervention=False):
    messages = [dict(role=m[1], content=m[2]) for m in re.finditer(
        r"<\|im_start\|>(system|user)\n(.*?)<\|im_end\|>", prompt, re.S)]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Expected historical system/user prompt")
    if intervention:
        messages[-1]["content"] += "\n" + PREMISE_INSTRUCTION
    return messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18766/v1/chat/completions")
    parser.add_argument("--model", default="asa-bonsai2-input-1117")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.data.read_text(encoding="utf-8").splitlines() if s.strip()]
    history = {
        row["id"]: row
        for row in map(json.loads, args.history.read_text(encoding="utf-8").splitlines())
    }
    if not 1 <= args.index <= len(rows):
        parser.error("Index outside the dataset")
    row = rows[args.index-1]
    args.out.mkdir(parents=True,exist_ok=False)
    plan = dict(started_utc=datetime.now(timezone.utc).isoformat(), index=args.index, id=row["id"],
        model=args.model, max_tokens=args.max_tokens, calls_per_arm=1, training_performed=False,
        panel="reused_development_case_exploratory_not_blind",
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        instruction=PREMISE_INSTRUCTION, expected_history_id=row["id"], QA_accuracy_measured=False)
    (args.out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2), encoding="utf-8")
    summary={}
    for arm in ['native','premise_instruction']:
        messages=messages_for(row['prompt'],arm!='native')
        payload=dict(model=args.model,messages=messages,max_tokens=args.max_tokens,
                     temperature=0,stream=False,thinking={'type':'disabled'})
        (args.out/f'request_{arm}.json').write_text(json.dumps(payload,ensure_ascii=False), encoding="utf-8")
        started=time.monotonic()
        try:
            request=Request(args.endpoint,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            with urlopen(request,timeout=args.timeout) as response: result=json.load(response)
            (args.out/f'response_{arm}.json').write_text(
                json.dumps(result,ensure_ascii=False,indent=2), encoding="utf-8")
            content=result['choices'][0]['message']['content']
            try: parsed=json.loads(content)
            except ValueError: parsed=None
            result_tokens=result.get('token_ids')
            historical=history[row['id']]['token_ids']
            summary[arm]=dict(seconds=round(time.monotonic()-started,2),
                finish_reason=result['choices'][0]['finish_reason'],valid_json=parsed is not None,
                next_action=parsed.get('next_action') if isinstance(parsed,dict) else None,
                historical_reproduced=(result_tokens==historical if arm=='native' and result_tokens is not None else None),
                historical_prefix_matches=(result_tokens==historical[:len(result_tokens)] if result_tokens is not None and arm=='native' else None),
                usage=result.get('usage'),asa=result.get('asa'))
        except Exception as exc:
            summary[arm]=dict(error=f'{type(exc).__name__}: {exc}',seconds=round(time.monotonic()-started,2))
        (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2), encoding="utf-8")
        print(json.dumps({'arm':arm,**summary[arm]},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
