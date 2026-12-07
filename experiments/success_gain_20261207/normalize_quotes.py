"""Convert source-quote outputs to native facts. Validate location, never infer entailment."""
import argparse
import hashlib
import json
from pathlib import Path
from prepare_source_review import whitespace_span

def normalize(output, documents):
    if not isinstance(output, dict):
        raise ValueError("Output is not an object")
    action = output.get("next_action")
    if action == "abstain":
        reason = output.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Missing abstention explanation")
        return dict(next_action=action, reason=reason), []
    if action != "answer_directly":
        raise ValueError("Unsupported final-round action")
    facts = output.get("supported_facts")
    if not isinstance(facts, list) or not facts:
        raise ValueError("Answer has no facts")
    sources = {f"E{i}":d["text"] for i,d in enumerate(documents,1)}
    native, audit = [], []
    for index, fact in enumerate(facts,1):
        if not isinstance(fact, dict) or not isinstance(fact.get("fact"), str) or not fact["fact"].strip():
            raise ValueError("Invalid fact")
        quotes = fact.get("source_quotes")
        if not isinstance(quotes, list) or not quotes:
            raise ValueError("A fact has no source quote")
        ids = []
        for reference in quotes:
            if not isinstance(reference, dict):
                raise ValueError("Invalid quotation record")
            eid, quote = reference.get("evidence_id"), reference.get("quote")
            if not isinstance(quote, str) or not quote.strip():
                raise ValueError("Empty quote")
            original = dict(reference)
            if eid in sources and quote in sources[eid]:
                pass
            elif eid in sources and (span := whitespace_span(sources[eid], quote)) is not None:
                quote = span
            else:
                matches = [(key, quote) for key,text in sources.items() if quote in text]
                if not matches:
                    matches = [(key, span) for key,text in sources.items()
                               if (span := whitespace_span(text, quote)) is not None]
                if len(matches) != 1:
                    raise ValueError("Wrong-source quotation has no unique exact/whitespace location")
                eid, quote = matches[0]
            ids.append(eid)
            audit.append(dict(fact_index=index, original=original,
                              located=dict(evidence_id=eid, quote=quote), semantic_entailment_certified=False))
        native.append(dict(fact=fact["fact"], evidence_ids=list(dict.fromkeys(ids))))
    return dict(next_action=action, supported_facts=native), audit

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--generated", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    rows = {x["id"]:x for x in map(json.loads, args.data.read_text(encoding="utf-8").splitlines())}
    seen = set()
    with args.out.open("x", encoding="utf-8") as f:
        for record in map(json.loads,args.generated.read_text(encoding="utf-8").splitlines()):
            if record["id"] in seen:
                raise ValueError("Duplicate prediction")
            seen.add(record["id"])
            row = rows[record["id"]]
            if record["prompt_sha256"] != hashlib.sha256(row["prompt"].encode()).hexdigest():
                raise ValueError("Prompt mismatch")
            record["quoted_raw_text"] = record["raw_text"]
            record["quoted_parsed"] = record["parsed"]
            try:
                native, audit = normalize(record["parsed"], row["documents"])
                record.update(parsed=native, raw_text=json.dumps(native,ensure_ascii=False),
                              quote_location_audit=audit, valid_json=True)
            except ValueError as e:
                # Do not drop the row or silently delete unsupported/invalid facts.
                record.update(parsed=None, valid_json=False, normalization_error=str(e))
            f.write(json.dumps(record, ensure_ascii=False)+"\n")
    args.out.with_suffix(".normalization.json").write_text(json.dumps(dict(
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        generated_sha256=hashlib.sha256(args.generated.read_bytes()).hexdigest(),
        normalized_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
        items=len(seen), semantic_entailment_certified=False), indent=2),encoding="utf-8")

if __name__ == "__main__":
    main()
