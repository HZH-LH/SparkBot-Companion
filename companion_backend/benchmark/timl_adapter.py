"""TimlMemBench raw-native JSONL adapter for the single-user companion service.

Public third-party conversations are ingested as explicitly attributed transcripts,
not as the companion owner's direct utterances. This is a lossy compatibility
adapter: the production API has no native multi-actor episodic ingestion endpoint.
"""
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import traceback
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server import CompanionService, OpenAICompatibleModel

os.environ["COMPANION_TIMING"] = "0"  # stdout is reserved for protocol JSON


def parse_instant(value):
    if not value:
        raise ValueError("source timestamp is missing")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("source timestamp has no timezone")
    return result.astimezone(timezone.utc)


def parse_interval(value):
    """A source turn may specify a range; do not invent an exact utterance time."""
    parts = value.split(" -> ") if isinstance(value, str) else []
    if len(parts) not in (1, 2):
        raise ValueError("invalid source timestamp interval")
    start = parse_instant(parts[0])
    end = parse_instant(parts[-1])
    if end < start:
        raise ValueError("source timestamp interval is reversed")
    return start, end


def transcript_chunks(session, max_chars=1800):
    """Preserve individual speakers/times/turn IDs, never truncate a turn."""
    if not isinstance(session.get("session_id"), str) or not session["session_id"]:
        raise ValueError("source session ID is missing")
    header = ("以下是第三方之间的对话记录，不是当前用户自述。仅记录各说话者明确说出的内容。"
              "来源会话标识 session_id=" + json.dumps(session["session_id"], ensure_ascii=False) + "：\n")
    chunks, lines = [], []
    last = None
    for turn in session.get("turns", []):
        if not isinstance(turn.get("text"), str) or not turn.get("speaker_id") or not turn.get("turn_id"):
            raise ValueError("source turn lacks text, speaker or turn ID")
        ts = turn.get("timestamp") or session.get("started_at")
        instant, _ = parse_interval(ts)
        if last is not None and instant < last:
            raise ValueError("source turns are not in chronological order")
        last = instant
        line = json.dumps({"turn_id":turn["turn_id"], "speaker_id":turn["speaker_id"],
                           "speaker_role":turn.get("speaker_role"), "timestamp":ts,
                           "text":turn["text"]}, ensure_ascii=False, separators=(",", ":"))
        if len(header) + len(line) > max_chars:
            raise ValueError("one attributed turn exceeds the input limit")
        if len(header) + sum(len(x)+1 for x in lines) + len(line) > max_chars:
            chunks.append(header + "\n".join(lines))
            lines = []
        lines.append(line)
    if lines:
        chunks.append(header + "\n".join(lines))
    return chunks


class Adapter:
    def __init__(self, model=None):
        self.temp = None
        self.model = model or OpenAICompatibleModel(os.environ["COMPANION_MODEL_BASE_URL"],
                      os.environ["COMPANION_MODEL_API_KEY"], os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash"))
        self.now = datetime(2000,1,1,tzinfo=timezone.utc)
        self.last = None
        self.sample = None

    def reset(self, sample):
        if self.temp:
            self.temp.cleanup()
        self.temp = tempfile.TemporaryDirectory(prefix="timl-sparkbot-")
        self.db_path = Path(self.temp.name) / "memory.db"
        self.service = CompanionService(self.db_path, self.model, clock=lambda:self.now)
        self.last, self.sample = None, sample

    def handle(self, req):
        kind = req.get("request_type")
        if kind == "reset":
            self.reset(req["sample_id"])
            return {"ok":True}
        if kind == "close":
            if self.temp:
                self.temp.cleanup()
            return {"ok":True}
        if self.temp is None or req.get("sample_id") != self.sample:
            raise ValueError("sample not reset or sample ID mismatch")
        if kind == "ingest_session":
            session = req["session"]
            start, _ = parse_interval(session.get("started_at"))
            _, end = parse_interval(session.get("ended_at") or session.get("started_at"))
            if end < start or (self.last is not None and start < self.last):
                raise ValueError("session timestamps overlap or go backwards")
            chunks = transcript_chunks(session)
            self.now = end
            for i, chunk in enumerate(chunks):
                message_id = hashlib.sha256((session["session_id"]+":"+str(i)).encode()).hexdigest()[:28]
                self.service.chat(session["session_id"], message_id, chunk)
            self.last = end
            return {"ok":True,"chunks":len(chunks)}
        if kind == "query":
            if req.get("mode") != "raw_native_cases":
                raise ValueError("only raw-native track supported; no gold memory injection")
            if self.last is None:
                raise ValueError("query with no ingested sessions")
            # Every question uses a fresh snapshot: previous questions cannot
            # alter memory, confirmations, history or delete another question's data.
            with tempfile.TemporaryDirectory(prefix="timl-query-") as folder:
                path = Path(folder)/"snapshot.db"
                with self.service.connect() as src, closing(sqlite3.connect(path)) as dst:
                    src.backup(dst)
                instant = self.last + timedelta(seconds=1)
                test = CompanionService(path, self.model, clock=lambda:instant)
                result = test.chat("eval-query", "eval-"+hashlib.sha256(req["task_id"].encode()).hexdigest()[:20], req["query"])
                return {"answer":result["reply"],"retrieved_memory_ids":[],"retrieved_texts":[],
                        "metadata":{"adapter":"attributed_transcript_v1", "query_time":"after_final_session", "isolated_query":True,
                                    "limitation":"single-user transcript ingestion; no native speaker/scope model"},"usage":{}}
        raise ValueError("unknown request_type")


def main():
    adapter = Adapter()
    for line in sys.stdin:
        try:
            request = json.loads(line)
            result = adapter.handle(request)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if request.get("request_type") == "close":
                break
        except Exception as exc:
            print(json.dumps({"error":f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
