"""Offline 256-dimensional exact-vector scan timings; synthetic data only."""
import json
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from semantic_memory import SemanticMemory
from server import CompanionService
from test_server import ScriptedModel

class SyntheticEmbedding:
    model="synthetic-256"
    dimensions=256

def main():
    out=[]
    with tempfile.TemporaryDirectory(prefix="vector-scale-") as folder:
        for size in (100,1000,10000):
            service=CompanionService(Path(folder)/f"{size}.db",ScriptedModel())
            vector=struct.pack("<256f",*([1.0]+[0.0]*255))
            other=struct.pack("<256f",*([0.0,1.0]+[0.0]*254))
            now="2026-11-01T00:00:00+00:00"
            with service.connect() as db:
                for i in range(size):
                    mid=f"m{i}"; text=f"合成记忆{i}"
                    db.execute("INSERT INTO turns VALUES (?,?,?,?,?)",(mid,"seed",text,"嗯",now))
                    db.execute("""INSERT INTO memories(id,summary,kind,status,source_text,source_message_id,created_at,layer,basis)
                        VALUES(?,?,?,?,?,?,?,'experience','model_extracted')""",(i+1,text,"experience","未知",text,mid,now))
                    db.execute("INSERT INTO memory_vectors VALUES (?,?,?,?,?,?)",(i+1,1,"synthetic-256",256,vector if i==0 else other,now))
            search=SemanticMemory(service.db_path,SyntheticEmbedding())
            timings=[]
            with service.connect() as db:
                for _ in range(5):
                    start=time.perf_counter(); hits=search.search(db,[1.0]+[0.0]*255); timings.append((time.perf_counter()-start)*1000)
                    assert hits == [1]
            out.append({"vectors":size,"dimensions":256,"median_ms":round(statistics.median(timings),2),"samples_ms":[round(t,2) for t in timings]})
    path=Path(__file__).parent/"results/semantic_search_scale.json"
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(out,ensure_ascii=False))

if __name__=="__main__": main()
