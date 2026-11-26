"""Seeded 121-memory real-model diagnostic; candidate recall is not mandatory speech."""
import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server import CompanionService, OpenAICompatibleModel
from semantic_memory import OpenAIEmbedding


class TracedModel(OpenAICompatibleModel):
    def __init__(self,*args):
        super().__init__(*args); self.selections=[]
    def complete(self,messages,json_output=False):
        result=super().complete(messages,json_output)
        if json_output and "记忆检索器" in messages[0]["content"]:
            context=json.loads(messages[-1]["content"])
            choices=json.loads(result)
            all_items=context["长期了解"]+context["近期近况"]+context["较早经历"]
            self.selections.append({"candidate_count":len(all_items),
                "target_available":any(x["id"]==1 for x in all_items),
                "target_selected":1 in choices.get("ids",[])})
        return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path(__file__).parent/"results/live_semantic_scale.json")
    args=parser.parse_args()
    if args.out.exists():
        raise SystemExit("output already exists; choose a new path")
    base=os.environ["COMPANION_MODEL_BASE_URL"]; key=os.environ["COMPANION_MODEL_API_KEY"]
    model_name=os.environ.get("COMPANION_MODEL_NAME","qwen3.8-flash")
    model_args=(base,key,model_name)
    records=[]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    def persist():
        args.out.write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    with tempfile.TemporaryDirectory(prefix="semantic-live-") as folder:
        source=Path(folder)/"source.db"
        seed=CompanionService(source,TracedModel(*model_args))
        with seed.connect() as db:
            now="2026-11-01T00:00:00+00:00"
            for i in range(121):
                text="我想去海风公园，那里让我感觉平静，但以前没去成。" if i==0 else f"我读了第{i}本书。"
                mid=f"source-{i}"
                db.execute("INSERT INTO turns VALUES (?,?,?,?,?)",(mid,"seed",text,"嗯",now))
                db.execute("""INSERT INTO memories(id,summary,kind,status,source_text,source_message_id,created_at,layer,basis,evidence)
                    VALUES(?,?,?,?,?,?,?,'experience','model_extracted',?)""",(i+1,text,"wish" if i==0 else "experience","未实现" if i==0 else "已提及",text,mid,now,text))
                db.execute("INSERT INTO memory_origins VALUES (?,?)",(i+1,mid))
        for label,enabled in (("recent_and_lexical",False),("semantic_enabled",True)):
            target=Path(folder)/(label+".db")
            with seed.connect() as src, closing(sqlite3.connect(target)) as dst: src.backup(dst)
            model=TracedModel(*model_args)
            embedder=OpenAIEmbedding(base,key) if enabled else None
            service=CompanionService(target,model,embedder=embedder)
            indexed=0
            if enabled:
                started=time.perf_counter()
                try:
                    indexed=service._semantic_future.result(timeout=120)
                except Exception as exc:
                    record={"mode":label,"error":f"index {type(exc).__name__}: {exc}"}
                    records.append(record); persist(); print(json.dumps(record,ensure_ascii=False),flush=True)
                    continue
                index_ms=round((time.perf_counter()-started)*1000)
                snapshot=Path(folder)/"indexed-before-query.db"
                with service.connect() as src, closing(sqlite3.connect(snapshot)) as dst: src.backup(dst)
            else:
                index_ms=0
            started=time.perf_counter()
            try:
                reply=service.chat("live","question","我现在有时间，不知道做点什么。")
            except Exception as exc:
                record={"mode":label,"error":f"query {type(exc).__name__}: {exc}"}
                records.append(record); persist(); print(json.dumps(record,ensure_ascii=False),flush=True)
                continue
            duration=round((time.perf_counter()-started)*1000)
            record={"mode":label,"seeded_memories":121,"indexed":indexed,"index_ms":index_ms,
                    "query_ms":duration,"selection":model.selections[-1],"reply":reply["reply"]}
            records.append(record); persist()
            if enabled:
                service._semantic_future.result(timeout=120)
                situations=[]
                for number, text in enumerate(("你好。", "我今天心情不好，只想让你听我说，先别给建议。")):
                    try:
                        case_db=Path(folder)/f"situation-{number}.db"
                        with closing(sqlite3.connect(snapshot)) as src, closing(sqlite3.connect(case_db)) as dst: src.backup(dst)
                        case_model=TracedModel(*model_args)
                        case_service=CompanionService(case_db,case_model,embedder=OpenAIEmbedding(base,key))
                        case_service._semantic_future.result(timeout=120)
                        answer=case_service.chat("situation",f"query-{number}",text)
                        situations.append({"input":text,"reply":answer["reply"],
                                           "selection":case_model.selections[-1] if case_model.selections else None})
                        case_service._semantic_future.result(timeout=120)
                    except Exception as exc:
                        situations.append({"input":text,"error":f"{type(exc).__name__}: {exc}"})
                    record["situations"]=situations; persist()
                record["situations"]=situations
                service.change_memory(1,1)
                with service.connect() as db:
                    record["target_vector_after_delete"]=db.execute("SELECT COUNT(*) FROM memory_vectors WHERE memory_id=1").fetchone()[0]
                try:
                    result=service.chat("fresh","after-delete","我现在有时间，不知道做点什么。")
                    record["after_delete_selection"]=model.selections[-1]
                    record["after_delete_reply"]=result["reply"]
                    service._semantic_future.result(timeout=120)
                except Exception as exc:
                    record["after_delete_error"]=f"{type(exc).__name__}: {exc}"
                persist()
            print(json.dumps(record,ensure_ascii=False),flush=True)
    persist()

if __name__=="__main__": main()
