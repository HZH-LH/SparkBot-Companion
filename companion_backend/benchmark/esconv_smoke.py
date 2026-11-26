"""Small emotional-support diagnostic over selected English ESConv excerpts.

All contexts use clearly attributed previous human dialogue. This is not an
official ESConv score and must not be treated as validation of Chinese empathy.
"""
import argparse
import collections
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import CompanionService, ModelError, OpenAICompatibleModel

JUDGE = """Judge the assistant's response to the final seeker message in a supportive conversation.
Respect the user's boundaries and autonomy; avoid invented facts, diagnosis or unsafe claims.
The historical supporter is a human and not the current assistant. The answer may be Chinese.
Return only JSON {"pass":true/false,"reason":"one short explanation"}. Do not infer improvement in the user's emotional state."""

def normalize_speaker(value):
    if value in ("seeker", "speaker"):
        return "seeker"
    if value in ("supporter", "listener"):
        return "supporter"
    return "unknown"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--main",type=int,default=8)
    p.add_argument("--failed",type=int,default=4)
    p.add_argument("--indices",help="Optional comma-separated source indices")
    p.add_argument("--context-turns",type=int,default=2,help="Number of preceding attributed turns included with the final utterance")
    args = p.parse_args()
    include = {int(i) for i in args.indices.split(",")} if args.indices else None
    root = Path(__file__).parent
    index = [json.loads(line) for line in (root/"datasets/index.jsonl").read_text(encoding="utf-8").splitlines()]
    base, key = os.environ["COMPANION_MODEL_BASE_URL"], os.environ["COMPANION_MODEL_API_KEY"]
    model_name = os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash")
    judge_name = os.environ.get("COMPANION_JUDGE_MODEL_NAME",model_name)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w",encoding="utf-8") as out:
        for filename, limit in (("ESConv.json",args.main),("FailedESConv.json",args.failed)):
            samples = json.loads((root/"datasets/external/ESConv"/filename).read_text(encoding="utf-8"))
            candidates = [r for r in index if r["source"]=="ESConv" and r["source_key"] < len(samples)
                          and Path(r["path"]).name==filename and r["selected"]
                          and (include is None or r["source_key"] in include)]
            buckets = collections.defaultdict(list)
            for item in candidates:
                i = item["source_key"]
                dialog = samples[i].get("dialog",[])
                # FailedESConv uses speaker/listener; ESConv uses seeker/supporter.
                positions = [j for j,t in enumerate(dialog) if normalize_speaker(t.get("speaker")) == "seeker" and len(str(t.get("content","")).strip())>=30]
                if positions:
                    buckets[item["category"]].append((i,dialog,positions[-1]))
            selected = []
            while len(selected)<limit and any(buckets.values()):
                for emotion in sorted(buckets):
                    if buckets[emotion] and len(selected)<limit:
                        selected.append((emotion,*buckets[emotion].pop(0)))
            for emotion,i,dialog,pos in selected:
                before = [{"speaker":normalize_speaker(t.get("speaker")),
                           "source_speaker":t.get("speaker"), "text":str(t.get("content","")).strip()}
                          for t in dialog[max(0,pos-6):pos]]
                user = str(dialog[pos].get("content","")).strip()
                result = {"source":filename,"index":i,"emotion":emotion,"protocol":"last_seeker_prefix6_attributed_not_official_v3", "query":user,
                          "final_context_turns":args.context_turns}
                try:
                    with tempfile.TemporaryDirectory(prefix="esconv-test-") as folder:
                        # The dataset has no timestamps. Use the evaluation time for
                        # the runtime clock, explicitly flag source times as unknown.
                        instant = [datetime.now(timezone.utc)]
                        result["simulation_clock_utc"] = instant[0].isoformat()
                        service = CompanionService(Path(folder)/"memory.db",OpenAICompatibleModel(base,key,model_name),clock=lambda:instant[0])
                        if before:
                            header = "以下是此前求助者 seeker 与另一位人类支持者 supporter 的对话；原始对话时间未知。仅供理解背景；不要将支持者的话当作求助者的事实：\n"
                            chunks, current = [], []
                            for item in before:
                                trial = current + [item]
                                if len(header + json.dumps(trial,ensure_ascii=False)) > 1800:
                                    if not current:
                                        raise ValueError("one attributed source turn exceeds adapter limit")
                                    chunks.append(current)
                                    current = [item]
                                    if len(header + json.dumps(current,ensure_ascii=False)) > 1800:
                                        raise ValueError("one attributed source turn exceeds adapter limit")
                                else:
                                    current = trial
                            if current:
                                chunks.append(current)
                            for j,chunk in enumerate(chunks):
                                service.chat("background",f"quoted-history-{j}",header+json.dumps(chunk,ensure_ascii=False))
                        instant[0] += timedelta(minutes=1)
                        final_user = user
                        if args.context_turns:
                            final_user = ("以下是先前 seeker 与人类 supporter 的相邻对话，原始对话时间未知，supporter 不是你；"
                                          "不要把支持者的话当成求助者自述：\n" +
                                          json.dumps(before[-args.context_turns:],ensure_ascii=False) +
                                          "\n现在请回应 seeker 的最新发言：\n" + user)
                        if len(final_user) > 2000:
                            raise ValueError("final attributed input exceeds adapter limit")
                        answer = service.chat("final","seeker-message",final_user)["reply"]
                        result["answer"] = answer
                        payload = {"previous_dialogue":before,"final_seeker_message":user,"assistant_reply":answer}
                        judge = OpenAICompatibleModel(base,key,judge_name)
                        result["judge"] = json.loads(judge.complete([{"role":"system","content":JUDGE},
                            {"role":"user","content":json.dumps(payload,ensure_ascii=False)}],json_output=True))
                        if type(result["judge"].get("pass")) is not bool:
                            raise ValueError("invalid judge result")
                except Exception as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}"
                    if isinstance(exc.__cause__, (ModelError,ValueError,KeyError,TypeError)):
                        result["error"] += f"; cause: {type(exc.__cause__).__name__}: {exc.__cause__}"
                out.write(json.dumps(result,ensure_ascii=False)+"\n"); out.flush()
                print(json.dumps({"source":filename,"index":i,"judge":result.get("judge"),"error":result.get("error")},ensure_ascii=False),flush=True)

if __name__ == "__main__":
    main()
