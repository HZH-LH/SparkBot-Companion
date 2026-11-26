"""Stratified Timl dev smoke evaluation; gold fields never enter the adapter."""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"datasets/external/TimlMemBench/code"))
from run_baseline_predictions import benchmark_root, load_sessions, raw_case_request, selected_cases, selected_ids
from timl_adapter import Adapter, parse_interval, transcript_chunks
from server import ModelError

AXES = ("activation_appropriateness", "revoke_correctness", "supersede_correctness",
        "boundary_preservation", "unsupported_reason_abstention", "write_op_accuracy",
        "scope_isolation", "provenance_recoverability", "proactive_overreach", "preserve_correctness")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--sample-id",help="Optional exact selected sample for an isolated retry")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("output already exists; choose a new path")
    path = benchmark_root(); sessions = load_sessions(path,"zh")
    allowed = selected_ids(path,"zh","dev","sample")
    grouped = collections.defaultdict(list)
    for family,case in selected_cases(path,"zh","all"):
        if case["sample_id"] not in allowed:
            continue
        try:
            for session in sessions[case["sample_id"]]:
                parse_interval(session["started_at"]); parse_interval(session["ended_at"]); transcript_chunks(session)
        except (ValueError,KeyError,TypeError):
            continue
        grouped[case["case_type"]].append((family,case))
    used, chosen = set(), []
    for axis in AXES:
        options = sorted(grouped[axis],key=lambda pair:hashlib.sha256(("sparkbot-v1|"+pair[1]["case_id"]).encode()).hexdigest())
        preferred = [item for item in options if item[1]["sample_id"] not in used]
        if preferred or options:
            item = (preferred or options)[0]
            chosen.append(item); used.add(item[1]["sample_id"])
    by_sample = collections.defaultdict(list)
    for family,case in chosen:
        if args.sample_id and case["sample_id"] != args.sample_id:
            continue
        by_sample[case["sample_id"]].append((family,case))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    lock=threading.Lock()
    def emit(row):
        with lock:
            with args.out.open("a",encoding="utf-8") as f:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
            print(json.dumps({"task_id":row["task_id"],"case_type":row["case_type"],"error":row.get("error")},ensure_ascii=False),flush=True)
    def work(entry):
        sample, cases = entry
        adapter = Adapter()
        try:
            adapter.handle({"request_type":"reset","sample_id":sample})
            for session in sessions[sample]:
                adapter.handle({"request_type":"ingest_session","sample_id":sample,"session":session})
        except Exception as exc:
            details = f"ingest {type(exc).__name__}: {exc}"
            if isinstance(exc.__cause__, (ModelError,ValueError,KeyError,TypeError)):
                details += f"; cause {type(exc.__cause__).__name__}: {exc.__cause__}"
            for family,case in cases:
                emit({"task_id":case["case_id"],"sample_id":sample,"case_type":case["case_type"],"error":details})
            if adapter.temp: adapter.temp.cleanup()
            return
        for family,case in cases:
            req=raw_case_request(case,"zh","sparkbot_stratified",family)
            start=time.perf_counter()
            try:
                response=adapter.handle(req)
                emit({"schema_version":"timlmembench_prediction_v1","baseline":req["baseline"],"language":"zh",
                      "mode":"raw_native_cases","task_type":family,"task_id":req["task_id"],"sample_id":sample,
                      "case_type":req["case_type"],"metrics":req["metrics"],"query":req["query"],
                      "answer":response["answer"],"retrieved_memory_ids":[],"retrieved_texts":[],
                      "adapter_metadata":response["metadata"],"adapter_usage":{},"elapsed_ms":round((time.perf_counter()-start)*1000,3)})
            except Exception as exc:
                emit({"task_id":case["case_id"],"sample_id":sample,"case_type":case["case_type"],"error":f"query {type(exc).__name__}: {exc}"})
        adapter.handle({"request_type":"close"})
    print(json.dumps({"selected_cases":sum(len(v) for v in by_sample.values()),"independent_samples":len(by_sample),"split":"dev"}),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work,by_sample.items()))

if __name__=="__main__":
    main()
