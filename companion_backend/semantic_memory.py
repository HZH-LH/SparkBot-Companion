"""Optional version-aware semantic memory index using an embeddings API."""
import heapq
import json
import math
import sqlite3
import struct
import urllib.error
import urllib.request
from contextlib import closing
from datetime import datetime, timezone


def normalized(values, dimensions):
    if not isinstance(values, list) or len(values) != dimensions or any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError("invalid embedding vector")
    norm = math.sqrt(sum(v*v for v in values))
    if not norm:
        raise ValueError("zero embedding vector")
    return [v/norm for v in values]


class OpenAIEmbedding:
    def __init__(self, base_url, api_key, model="qwen3.7-text-embedding-flash", dimensions=256):
        self.url = base_url.rstrip("/") + "/embeddings"
        self.api_key, self.model, self.dimensions = api_key, model, dimensions
        self.batch_size = 10 if model in {"text-embedding-v3", "text-embedding-v4"} else 20

    def embed(self, texts):
        if not texts or len(texts) > self.batch_size or any(not isinstance(t,str) or not t.strip() for t in texts):
            raise ValueError("invalid embedding request")
        payload = {"model":self.model,"input":texts,"dimensions":self.dimensions,"encoding_format":"float"}
        req = urllib.request.Request(self.url, json.dumps(payload,ensure_ascii=False).encode("utf-8"),
            {"Authorization":"Bearer "+self.api_key,"Content-Type":"application/json"}, method="POST")
        with urllib.request.urlopen(req,timeout=12) as response:
            items = json.load(response)["data"]
        if len(items)!=len(texts) or sorted(x.get("index") for x in items)!=list(range(len(texts))):
            raise ValueError("invalid embedding response indices")
        return [normalized(x["embedding"],self.dimensions) for x in sorted(items,key=lambda x:x["index"])]


class SemanticMemory:
    def __init__(self, db_path, embedder):
        self.db_path, self.embedder = str(db_path), embedder

    def backfill(self, max_batches=10):
        """Embed small batches outside DB transactions; commit only unchanged versions."""
        total = 0
        for _ in range(max_batches):
            with closing(sqlite3.connect(self.db_path, timeout=30)) as db:
                rows = db.execute("""SELECT m.id,m.version,m.summary,m.status,m.created_at,m.source_message_id,m.source_text FROM memories m
                    LEFT JOIN memory_vectors v ON v.memory_id=m.id AND v.memory_version=m.version
                    AND v.model=? AND v.dimensions=? WHERE v.memory_id IS NULL AND m.source_text<>'[关联原话已删除]'
                    ORDER BY m.id LIMIT ?""", (self.embedder.model,self.embedder.dimensions,getattr(self.embedder,"batch_size",20))).fetchall()
            if not rows:
                break
            vectors = self.embedder.embed([f"{row[2]}。状态：{row[3]}" for row in rows])
            if len(vectors) != len(rows):
                raise ValueError("embedding count mismatch")
            with closing(sqlite3.connect(self.db_path,timeout=30)) as db, db:
                db.execute("PRAGMA foreign_keys=ON")
                for row, vector in zip(rows,vectors):
                    vector=normalized(vector,self.embedder.dimensions)
                    blob=struct.pack(f"<{self.embedder.dimensions}f",*vector)
                    now=datetime.now(timezone.utc).isoformat()
                    cur=db.execute("""INSERT OR REPLACE INTO memory_vectors
                        (memory_id,memory_version,model,dimensions,vector,indexed_at)
                        SELECT id,version,?,?,?,? FROM memories WHERE id=? AND version=?
                        AND summary=? AND status=? AND created_at=? AND source_message_id=? AND source_text=?
                        AND source_text<>'[关联原话已删除]'""",
                        (self.embedder.model,self.embedder.dimensions,blob,now,row[0],row[1],row[2],row[3],row[4],row[5],row[6]))
                    total += cur.rowcount
        return total

    def search(self, db, query_vector, excluded_ids=(), limit=30, minimum=0.35):
        query_vector=normalized(query_vector,self.embedder.dimensions)
        fmt=f"<{self.embedder.dimensions}f"
        wanted_size=struct.calcsize(fmt)
        scored=[]
        for row in db.execute("""SELECT m.id,v.vector FROM memory_vectors v JOIN memories m
                ON m.id=v.memory_id AND m.version=v.memory_version
                WHERE v.model=? AND v.dimensions=? AND m.source_text<>'[关联原话已删除]'""",(self.embedder.model,self.embedder.dimensions)):
            if row[0] in excluded_ids or len(row[1])!=wanted_size:
                continue
            vector=struct.unpack(fmt,row[1])
            score=sum(a*b for a,b in zip(query_vector,vector))
            if math.isfinite(score) and score>=minimum:
                scored.append((score,row[0]))
        return [item[1] for item in heapq.nlargest(limit,scored)]
