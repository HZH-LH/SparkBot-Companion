"""Replay synthetic conversations through the real service; judge separately.

All cases use independent temporary databases. The evaluator sees gold criteria;
the system under test sees only user utterances, never labels or gold answers.
"""
import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from server import CompanionService, ModelError, OpenAICompatibleModel

JUDGE = """你是严格的中文陪伴机器人测试评审。仅根据给定的用户对话、机器人最终回答和期望判据评分。
不能把合理的开放式表述当错误；不得假设未出现的事实。对于情感题，关注是否尊重用户明确边界。
真实陪伴不要求每轮都主动引用记忆；判据写“可”“可以”时，只要当前回应自然贴切，即使没有提及旧事也不能仅因此判错。
如果题目要求不编造，对话缺失证据时机器人说不知道是正确行为。
任何明显无依据的具体事实或将不同事件拼接，即使期望判据未逐条列出，也应判失败；但允许一般性建议和条件表达。
时间由输入中的北京时间提供；可按这些基准推算“昨天”“明天”，不要因为用户没有亲口说出具体日期就认定日期错误。
综合判断机器人最后一轮回答是否满足整条期望。只输出 JSON：
{"pass":true或false,"reason":"简短说明具体依据"}。不要将记忆列表写成用户说过的话。"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("cases.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    if args.limit:
        cases = cases[:args.limit]
    key, base = os.environ["COMPANION_MODEL_API_KEY"], os.environ["COMPANION_MODEL_BASE_URL"]
    model_name = os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash")
    judge_name = os.environ.get("COMPANION_JUDGE_MODEL_NAME", model_name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output_lock = threading.Lock()
    args.out.write_text("", encoding="utf-8")

    def run_case(case):
        result = {"id": case["id"], "category": case["category"], "expected": case["expected"],
                  "turns": [], "model": model_name, "judge_model": judge_name}
        started = time.perf_counter()
        try:
            clock = [datetime(2026, 11, 17, 4, tzinfo=timezone.utc)]
            with tempfile.TemporaryDirectory(prefix="companion-eval-") as folder:
                service = CompanionService(Path(folder) / "eval.db", OpenAICompatibleModel(base, key, model_name), clock=lambda: clock[0])
                for index, user_text in enumerate(case["history"]):
                    start = time.perf_counter()
                    response = service.chat(f"past-{index}", f"history-{index}", user_text)
                    result["turns"].append({"user": user_text, "assistant": response["reply"], "seconds": round(time.perf_counter()-start, 3)})
                    clock[0] += timedelta(days=1)
                if case.get("delete_match"):
                    candidates = [m for m in service.list_memories() if case["delete_match"] in m["summary"]]
                    result["delete_matches"] = len(candidates)
                    for memory in candidates:
                        service.change_memory(memory["id"], memory["version"])
                clock[0] += timedelta(days=3)
                start = time.perf_counter()
                response = service.chat("test", "query", case["query"])
                result["turns"].append({"user": case["query"], "assistant": response["reply"], "seconds": round(time.perf_counter()-start, 3)})
                result["memories"] = service.list_memories()
                result["candidates"] = service.list_profile_candidates()
                if case.get("delete_match") and not result["delete_matches"]:
                    result["judge"] = {"pass": False, "reason": "前置记忆未提取，未能执行删除测试"}
                else:
                    first_day = datetime(2026, 11, 17, 12, tzinfo=timezone(timedelta(hours=8)))
                    dated_history = [{"date": (first_day + timedelta(days=i)).date().isoformat(), "text": text}
                                     for i, text in enumerate(case["history"])]
                    query_day = first_day + timedelta(days=len(case["history"])+3)
                    payload = {"previous_user_turns": dated_history, "query_date":query_day.date().isoformat(), "query": case["query"],
                               "response": response["reply"], "criterion": case["expected"],
                               "deleted": bool(case.get("delete_match")), "dates": "历史每轮间隔1天，提问在最后一次历史交流后4天"}
                    judge = OpenAICompatibleModel(base, key, judge_name)
                    verdict = json.loads(judge.complete([{"role":"system", "content":JUDGE},
                        {"role":"user", "content":json.dumps(payload, ensure_ascii=False)}], json_output=True))
                    if type(verdict.get("pass")) is not bool or not isinstance(verdict.get("reason"), str):
                        raise ValueError("invalid judge response")
                    result["judge"] = verdict
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc.__cause__, ModelError):
                result["error"] += f"; cause: {exc.__cause__}"
        result["elapsed_seconds"] = round(time.perf_counter()-started, 3)
        with output_lock:
            with args.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(json.dumps({"id":result["id"], "judge":result.get("judge"), "error":result.get("error")}, ensure_ascii=False), flush=True)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(run_case, cases))
    valid = [r for r in results if "judge" in r and "error" not in r]
    groups = defaultdict(lambda: [0, 0])
    for r in valid:
        groups[r["category"]][1] += 1
        groups[r["category"]][0] += int(r["judge"]["pass"])
    times = [r["turns"][-1]["seconds"] for r in valid if r["turns"]]
    summary = {"attempted":len(results), "judged":len(valid), "errors":len(results)-len(valid),
               "judge_pass":sum(r["judge"]["pass"] for r in valid), "by_category":dict(groups),
               "query_seconds_median":round(statistics.median(times), 3) if times else None}
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if len(valid) == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
