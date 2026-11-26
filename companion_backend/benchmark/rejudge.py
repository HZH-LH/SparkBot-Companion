"""Rejudge existing responses without replaying or modifying the tested system."""
import concurrent.futures
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import JUDGE, OpenAICompatibleModel

source = Path(sys.argv[1])
target = Path(sys.argv[2])
items = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
key, base = os.environ["COMPANION_MODEL_API_KEY"], os.environ["COMPANION_MODEL_BASE_URL"]
model = os.environ.get("COMPANION_JUDGE_MODEL_NAME", os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash"))

def judge(item):
    if item.get("error"):
        return {"id":item["id"], "error":item["error"]}
    if "delete_matches" in item and not item["delete_matches"]:
        return {"id":item["id"], "judge":{"pass":False, "reason":"前置记忆未提取，无法执行删除测试"}}
    turns = item["turns"]
    day = date(2026, 11, 17)
    payload = {"previous_user_turns":[{"date":(day+timedelta(days=i)).isoformat(), "text":t["user"]} for i,t in enumerate(turns[:-1])],
               "query_date":(day+timedelta(days=len(turns)-1+3)).isoformat(),
               "query":turns[-1]["user"], "response":turns[-1]["assistant"], "criterion":item["expected"],
               "deleted": "delete_matches" in item, "dates":"历史每轮间隔1天，提问在最后一次历史交流后4天"}
    try:
        result = OpenAICompatibleModel(base, key, model).complete([{"role":"system", "content":JUDGE},
                     {"role":"user", "content":json.dumps(payload, ensure_ascii=False)}], json_output=True)
        verdict = json.loads(result)
        if type(verdict.get("pass")) is not bool or not isinstance(verdict.get("reason"), str):
            raise ValueError("invalid verdict")
        return {"id":item["id"], "judge":verdict}
    except Exception as exc:
        return {"id":item["id"], "error":f"{type(exc).__name__}: {exc}"}

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    results = list(pool.map(judge, items))
target.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in results), encoding="utf-8")
for result in results:
    print(json.dumps(result,ensure_ascii=False), flush=True)
