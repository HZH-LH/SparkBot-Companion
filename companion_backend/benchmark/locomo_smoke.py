"""Small, explicitly non-official LoCoMo prefix diagnostic; uses isolated memory."""
import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from timl_adapter import Adapter

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--questions", type=int, default=8)
    ap.add_argument("--sample-index", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    source = Path(__file__).parent/"datasets/external/locomo/data/locomo10.json"
    sample = json.loads(source.read_text(encoding="utf-8"))[args.sample_index]
    convo = sample["conversation"]
    count = args.sessions or sum(bool(re.fullmatch(r"session_\d+", key)) for key in convo)
    if count < 1:
        raise ValueError("no sessions selected")
    adapter = Adapter()
    adapter.handle({"request_type":"reset", "sample_id":sample["sample_id"]})
    for n in range(1, count+1):
        raw = convo[f"session_{n}_date_time"]
        ts = datetime.strptime(raw, "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone(timedelta(hours=8))).isoformat()
        turns = [{"turn_id":t["dia_id"],"speaker_id":t["speaker"],"speaker_role":"participant",
                  "timestamp":ts,"text":t["text"]} for t in convo[f"session_{n}"]]
        adapter.handle({"request_type":"ingest_session", "sample_id":sample["sample_id"],
                        "session":{"session_id":f"locomo-{n}","started_at":ts,"ended_at":ts,"turns":turns}})
        print(f"ingested session {n}", flush=True)
    candidates = []
    for i, q in enumerate(sample["qa"]):
        ids = q.get("evidence", [])
        if ids and all(re.fullmatch(r"D[0-9]+:[0-9]+", str(x)) and int(x.split(":")[0][1:]) <= count for x in ids):
            candidates.append((i,q))
    selected = []
    for cat in (1,2,3,4,5):
        selected.extend([(i,q) for i,q in candidates if q.get("category")==cat][:2])
    selected = selected[:args.questions]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w",encoding="utf-8") as f:
        for i, q in selected:
            req = {"request_type":"query","sample_id":sample["sample_id"],"mode":"raw_native_cases",
                   "task_id":f"q{i}","query":q["question"]}
            try:
                response = adapter.handle(req)
                row = {"sample_id":sample["sample_id"],"qa_index":i,"category":q["category"],
                       "question":q["question"],"expected":q.get("answer"),"evidence":q.get("evidence"),
                       "answer":response["answer"],"protocol":f"prefix_only_{count}_no_native_multispeaker"}
            except Exception as exc:
                row = {"qa_index":i,"error":f"{type(exc).__name__}: {exc}"}
            f.write(json.dumps(row,ensure_ascii=False)+"\n"); f.flush()
            print(json.dumps({"qa_index":i,"error":row.get("error")},ensure_ascii=False),flush=True)
    adapter.handle({"request_type":"close"})

if __name__ == "__main__":
    main()
