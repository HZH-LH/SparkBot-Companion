"""Deterministic latency/evidence check for optional parallel observation inference."""
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server import CompanionService
from test_server import ScriptedModel


class DelayedModel(ScriptedModel):
    def complete(self,messages,json_output=False):
        system=messages[0]["content"]
        if json_output and "值得未来陪伴" in system:
            time.sleep(0.03)
            text=json.loads(messages[-1]["content"])["用户原话"]
            return json.dumps({"memories":[{"summary":text,"kind":"experience","status":"已发生","evidence":text}],"observations":[]},ensure_ascii=False)
        if not json_output and system.startswith("你是温暖自然"):
            time.sleep(0.12); return "我在听。"
        if json_output and "事实核对器" in system:
            time.sleep(0.16); return '{"ok":true}'
        if json_output and "观察候选提取器" in system:
            time.sleep(0.16)
            data=json.loads(messages[-1]["content"]); old=data["过去不同交流的原话"][0]
            return json.dumps({"observations":[{"subject":"user","kind":"habit","summary":"晚饭后可能散步","from_memory_id":old["id"],
                        "prior_quote":old["source_text"],"current_quote":data["当前用户原话"]}]},ensure_ascii=False)
        return super().complete(messages,json_output)


def main():
    results=[]
    with tempfile.TemporaryDirectory(prefix="observe-latency-") as folder:
        for enabled in (False,True):
            for repeat in range(3):
                service=CompanionService(Path(folder)/f"{enabled}-{repeat}.db",DelayedModel(),parallel_observation=enabled)
                service.chat("first","a","我晚饭后散步了。")
                start=time.perf_counter(); reply=service.chat("second","b","我今天晚饭后又散步了。")
                elapsed=round((time.perf_counter()-start)*1000,2)
                candidates=service.list_profile_candidates()
                results.append({"parallel_observation":enabled,"repeat":repeat,"chat_ms":elapsed,
                                "reply":reply["reply"],"candidate_count":len(candidates),
                                "candidate_evidence_count":len(candidates[0]["sources"]) if candidates else 0})
    print(json.dumps({"runs":results,"median_ms":{str(enabled):round(statistics.median(x["chat_ms"] for x in results if x["parallel_observation"]==enabled),2) for enabled in (False,True)}},ensure_ascii=False))
    path=Path(__file__).parent/"results/observation_overlap_offline.json"
    path.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__": main()
