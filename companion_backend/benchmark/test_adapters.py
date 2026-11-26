import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_server import ScriptedModel
from timl_adapter import Adapter, parse_interval, transcript_chunks
from esconv_smoke import normalize_speaker


def session(sid="s1", start="2026-01-01T10:00:00+08:00"):
    return {"session_id":sid,"started_at":start,"ended_at":start,"turns":[
        {"turn_id":sid+"-1","speaker_id":"A","speaker_role":"contact","timestamp":start,"text":"我想去公园。"},
        {"turn_id":sid+"-2","speaker_id":"B","speaker_role":"user","timestamp":start,"text":"我不想去。"}]}


class AdapterTests(unittest.TestCase):
    def test_esconv_source_roles_are_preserved(self):
        self.assertEqual(normalize_speaker("seeker"), "seeker")
        self.assertEqual(normalize_speaker("speaker"), "seeker")
        self.assertEqual(normalize_speaker("supporter"), "supporter")
        self.assertEqual(normalize_speaker("listener"), "supporter")
        self.assertEqual(normalize_speaker("other"), "unknown")
    def test_attribution_and_timestamps_preserved(self):
        chunk = transcript_chunks(session())[0]
        for token in ('不是当前用户自述', '"speaker_id":"A"', '"speaker_id":"B"',
                      '2026-01-01T10:00:00+08:00', '我想去公园。', '我不想去。'):
            self.assertIn(token, chunk)

    def test_chunk_boundaries_preserve_every_turn(self):
        source = session()
        chunks = transcript_chunks(source, max_chars=240)
        self.assertEqual(len(chunks), 2)
        for turn in source["turns"]:
            self.assertEqual(sum(turn["turn_id"] in chunk for chunk in chunks), 1)

    def test_interval_timestamp_is_preserved_without_assigning_exact_time(self):
        value = "2026-01-01T23:40:00+08:00 -> 2026-01-02T00:05:00+08:00"
        start, end = parse_interval(value)
        self.assertLess(start, end)
        item = session()
        item["turns"][0]["timestamp"] = value
        item["turns"][1]["timestamp"] = value
        self.assertIn(value, transcript_chunks(item)[0])
        with self.assertRaises(ValueError):
            parse_interval("2026-01-02T00:05:00+08:00 -> 2026-01-01T23:40:00+08:00")

    def test_session_interval_uses_end_for_replay_clock(self):
        adapter = Adapter(ScriptedModel())
        adapter.handle({"request_type":"reset", "sample_id":"range"})
        item = session()
        interval = "2026-01-01T23:40:00+08:00 -> 2026-01-02T00:05:00+08:00"
        item["started_at"] = item["ended_at"] = interval
        for turn in item["turns"]:
            turn["timestamp"] = interval
        adapter.handle({"request_type":"ingest_session", "sample_id":"range", "session":item})
        self.assertEqual(adapter.last, parse_interval(interval)[1])
        adapter.handle({"request_type":"close"})

    def test_query_snapshot_does_not_mutate_ingested_state(self):
        adapter = Adapter(ScriptedModel())
        adapter.handle({"request_type":"reset", "sample_id":"one"})
        adapter.handle({"request_type":"ingest_session", "sample_id":"one", "session":session()})
        with adapter.service.connect() as db:
            before = (db.execute("select count(*) from turns").fetchone()[0],
                      db.execute("select count(*) from memories").fetchone()[0])
        request = {"request_type":"query","sample_id":"one","mode":"raw_native_cases", "task_id":"q1","query":"A说过什么？"}
        self.assertTrue(adapter.handle(request)["metadata"]["isolated_query"])
        self.assertTrue(adapter.handle({**request,"task_id":"q2"})["answer"])
        with adapter.service.connect() as db:
            after = (db.execute("select count(*) from turns").fetchone()[0],
                     db.execute("select count(*) from memories").fetchone()[0])
        self.assertEqual(before, after)
        with self.assertRaises(ValueError):
            adapter.handle({**request,"mode":"canonical_qa"})
        with self.assertRaises(ValueError):
            adapter.handle({"request_type":"ingest_session", "sample_id":"one", "session":session("older", "2025-01-01T00:00:00+08:00")})
        adapter.handle({"request_type":"close"})


if __name__ == "__main__":
    unittest.main()
