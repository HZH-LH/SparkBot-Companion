import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from server import CompanionService
from test_server import ScriptedModel


class FakeEmbedding:
    model="fake-v1"
    dimensions=2
    def embed(self, texts):
        return [[1.0,0.0] if ("海风公园" in text or "有空" in text) else [0.0,1.0] for text in texts]


def insert_memory(db, index, text):
    now="2026-11-01T00:00:00+00:00"; mid=f"seed-{index}"
    db.execute("INSERT INTO turns VALUES (?,?,?,?,?)",(mid,"seed",text,"嗯",now))
    db.execute("""INSERT INTO memories(id,summary,kind,status,source_text,source_message_id,created_at,layer,basis,evidence)
        VALUES(?,?,?,?,?,?,?,'experience','model_extracted',?)""",(index+1,text,"experience","已提及",text,mid,now,text))
    db.execute("INSERT INTO memory_origins VALUES (?,?)",(index+1,mid))


class SemanticMemoryTests(unittest.TestCase):
    def test_small_memory_set_does_not_request_query_embedding(self):
        class CountingEmbedding(FakeEmbedding):
            def __init__(self): self.calls=[]
            def embed(self,texts):
                self.calls.extend(texts)
                return super().embed(texts)
        with tempfile.TemporaryDirectory() as folder:
            embedder=CountingEmbedding(); service=CompanionService(Path(folder)/"db.sqlite",ScriptedModel(),embedder=embedder)
            service._semantic_future.result(timeout=5)
            with service.connect() as db: insert_memory(db,0,"我想去海风公园。")
            service.schedule_semantic_index().result(timeout=5)
            service.chat("s","small-query","你好。")
            service._semantic_future.result(timeout=5)
            self.assertNotIn("你好。",embedder.calls)

    def test_implicit_old_recall_and_delete_purge(self):
        with tempfile.TemporaryDirectory() as folder:
            model=ScriptedModel(); service=CompanionService(Path(folder)/"db.sqlite",model,embedder=FakeEmbedding())
            service._semantic_future.result(timeout=5)
            with service.connect() as db:
                for index in range(121):
                    insert_memory(db,index,"我想去海风公园但没时间。" if index==0 else f"我读了第{index}本书。")
            service.schedule_semantic_index().result(timeout=10)
            status=service.semantic_status()
            self.assertEqual(status["indexed"],121)
            self.assertEqual(status["pending"],0)
            service.chat("new","q1","我现在有空，不知道做什么。")
            select=next(c[0] for c in reversed(model.calls) if c[1] and "记忆检索器" in c[0][0]["content"])
            data=json.loads(select[-1]["content"])
            self.assertTrue(any(x["id"]==1 for layer in ("长期了解","近期近况","较早经历") for x in data[layer]))
            service._semantic_future.result(timeout=10)
            service.change_memory(1,1)
            with service.connect() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM memory_vectors WHERE memory_id=1").fetchone())

    def test_update_invalidates_old_vector(self):
        with tempfile.TemporaryDirectory() as folder:
            service=CompanionService(Path(folder)/"db.sqlite",ScriptedModel(),embedder=FakeEmbedding())
            service._semantic_future.result(timeout=5)
            with service.connect() as db:
                insert_memory(db,0,"我想去海风公园。")
            service.schedule_semantic_index().result(timeout=5)
            service.change_memory(1,1,{"summary":"我后来去了海风公园", "kind":"experience", "status":"已去", "source_text":"我后来去了海风公园"})
            with service.connect() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM memory_vectors WHERE memory_id=1").fetchone())

    def test_delete_all_purges_vectors(self):
        with tempfile.TemporaryDirectory() as folder:
            service=CompanionService(Path(folder)/"db.sqlite",ScriptedModel(),embedder=FakeEmbedding())
            service._semantic_future.result(timeout=5)
            with service.connect() as db:
                insert_memory(db,0,"我想去海风公园。")
                insert_memory(db,1,"我喜欢画画。")
            service.schedule_semantic_index().result(timeout=5)
            service.delete_all_data()
            with service.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM memory_vectors").fetchone()[0],0)

    def test_redacted_shared_source_cannot_be_reindexed(self):
        with tempfile.TemporaryDirectory() as folder:
            model=ScriptedModel(); service=CompanionService(Path(folder)/"db.sqlite",model,embedder=FakeEmbedding())
            service._semantic_future.result(timeout=5)
            with service.connect() as db:
                insert_memory(db,0,"我想去海风公园。")
                db.execute("""INSERT INTO memories(id,summary,kind,status,source_text,source_message_id,created_at,layer,basis,evidence)
                    VALUES(2,'另一条关联记忆','experience','未知','我想去海风公园。','seed-0','2026-11-01T00:00:00+00:00','experience','model_extracted','海风公园')""")
                db.execute("INSERT INTO memory_origins VALUES (2,'seed-0')")
            service.schedule_semantic_index().result(timeout=5)
            service.change_memory(1,1)
            service.schedule_semantic_index().result(timeout=5)
            with service.connect() as db:
                self.assertEqual(db.execute("SELECT source_text FROM memories WHERE id=2").fetchone()[0],"[关联原话已删除]")
                self.assertIsNone(db.execute("SELECT 1 FROM memory_vectors WHERE memory_id=2").fetchone())
            service.chat("fresh","after-redaction","你好")
            self.assertFalse(any(call[1] and "记忆检索器" in call[0][0]["content"] for call in model.calls))
            service._semantic_future.result(timeout=5)

    def test_deleted_or_updated_during_embedding_cannot_restore_stale_vector(self):
        class BlockingEmbedding(FakeEmbedding):
            def __init__(self):
                self.started=threading.Event(); self.proceed=threading.Event()
            def embed(self,texts):
                self.started.set()
                if not self.proceed.wait(5):
                    raise RuntimeError("test timed out")
                return super().embed(texts)
        with tempfile.TemporaryDirectory() as folder:
            embedder=BlockingEmbedding(); service=CompanionService(Path(folder)/"db.sqlite",ScriptedModel(),embedder=embedder)
            service._semantic_future.result(timeout=5)
            with service.connect() as db:
                insert_memory(db,0,"我想去海风公园。")
            with ThreadPoolExecutor(max_workers=1) as pool:
                job=pool.submit(service.semantic.backfill,1)
                self.assertTrue(embedder.started.wait(5))
                service.change_memory(1,1)
                embedder.proceed.set()
                job.result(timeout=5)
            with service.connect() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM memory_vectors WHERE memory_id=1").fetchone())

    def test_update_during_embedding_cannot_write_previous_version(self):
        class BlockingEmbedding(FakeEmbedding):
            def __init__(self):
                self.started=threading.Event(); self.proceed=threading.Event()
            def embed(self,texts):
                self.started.set()
                if not self.proceed.wait(5): raise RuntimeError("test timed out")
                return super().embed(texts)
        with tempfile.TemporaryDirectory() as folder:
            embedder=BlockingEmbedding(); service=CompanionService(Path(folder)/"db.sqlite",ScriptedModel(),embedder=embedder)
            service._semantic_future.result(timeout=5)
            with service.connect() as db:
                insert_memory(db,0,"我想去海风公园。")
            with ThreadPoolExecutor(max_workers=1) as pool:
                job=pool.submit(service.semantic.backfill,1)
                self.assertTrue(embedder.started.wait(5))
                service.change_memory(1,1,{"summary":"后来不想去公园了", "kind":"experience", "status":"已改变", "source_text":"后来不想去公园了"})
                embedder.proceed.set(); job.result(timeout=5)
            with service.connect() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM memory_vectors WHERE memory_id=1").fetchone())


if __name__=="__main__":
    unittest.main()
