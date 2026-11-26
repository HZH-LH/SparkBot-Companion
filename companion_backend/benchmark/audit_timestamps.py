"""Audit upstream Chinese sessions without sending any data to a model."""
import collections
import json
from pathlib import Path
from timl_adapter import parse_interval, transcript_chunks

root = Path(__file__).parent
p = root/"datasets/external/TimlMemBench/data/timlmembench/zh/canonical/sessions.jsonl"
rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
bad = []
valid_turns = valid_chunks = 0
for session in rows:
    try:
        parse_interval(session["started_at"]); parse_interval(session["ended_at"])
        chunks = transcript_chunks(session)
        for turn in session["turns"]:
            if sum(turn["turn_id"] in chunk for chunk in chunks) != 1:
                raise ValueError("turn ID not preserved exactly once")
        valid_turns += len(session["turns"]); valid_chunks += len(chunks)
    except (ValueError, KeyError, TypeError, AssertionError) as exc:
        bad.append({"session_id":session.get("session_id"), "world_id":session.get("world_id"),
                    "error_type":type(exc).__name__, "reason":str(exc)})
result = {"sessions":len(rows), "valid_sessions":len(rows)-len(bad), "rejected_sessions":len(bad),
          "rejected_worlds":len({item["world_id"] for item in bad}), "valid_turns":valid_turns,
          "valid_chunks":valid_chunks, "failures":bad}
output = root/"results/timl_timestamp_audit.json"
output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k!="failures"},ensure_ascii=False))
