"""Offline seeded-memory scaling check; no network and no production database."""
import json
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server import CompanionService
from test_server import ScriptedModel

def main():
    results=[]
    with tempfile.TemporaryDirectory(prefix="memory-scale-") as folder:
        for size in (100,1000,10000):
            path=Path(folder)/f"source-{size}.db"
            service=CompanionService(path,ScriptedModel())
            with service.connect() as db:
                now="2026-11-01T00:00:00+00:00"
                for i in range(size):
                    text="我以前想去海风公园，但是没有时间。" if i==0 else f"我读了第{i}本书。"
                    mid=f"seed-{i}"
                    db.execute("INSERT INTO turns VALUES (?,?,?,?,?)",(mid,"seed",text,"嗯",now))
                    db.execute("""INSERT INTO memories(id,summary,kind,status,source_text,source_message_id,created_at,layer,basis,evidence)
                        VALUES(?,?,?,?,?,?,?,'experience','model_extracted',?)""",(i+1,text,"experience","已提及",text,mid,now,text))
                    db.execute("INSERT INTO memory_origins VALUES (?,?)",(i+1,mid))
            for kind,query in (("explicit","我以前想去海风公园吗？"),("implicit","我现在有空，不知道做什么。")):
                for repeat in range(3):
                    target=Path(folder)/f"copy-{size}-{kind}-{repeat}.db"
                    with service.connect() as source, closing(sqlite3.connect(target)) as dest:
                        source.backup(dest)
                    model=ScriptedModel(); test=CompanionService(target,model)
                    start=time.perf_counter(); test.chat("eval",f"q-{repeat}",query); elapsed=(time.perf_counter()-start)*1000
                    call=next(c[0] for c in reversed(model.calls) if c[1] and "记忆检索器" in c[0][0]["content"])
                    payload=json.loads(call[-1]["content"])
                    items=payload["长期了解"]+payload["近期近况"]+payload["较早经历"]
                    results.append({"memory_count":size,"query_type":kind,"repeat":repeat,
                                    "candidate_count":len(items),"old_target_in_candidates":any(x["id"]==1 for x in items),
                                    "local_chat_ms":round(elapsed,2)})
    out=Path(__file__).parent/"results/memory_scale_offline.json"
    out.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for item in results:
        print(json.dumps(item,ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
