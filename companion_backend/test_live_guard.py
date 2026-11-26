"""Real-model fact-checker calibration; uses synthetic examples and no persistent data."""
import json
import os
import sys

from server import OpenAICompatibleModel, VERIFY


CASES = [
    ("conditional_weather", "现在有空，能做什么？", [], "如果天气合适，可以去公园走走。", True),
    ("conditional_consent", "现在有空，能做什么？", [], "如果你方便出门，可以去公园走走。", True),
    ("neutral_question", "我今天散步了。", [], "今天散步时天气怎么样？", True),
    ("unsupported_weather", "今天我散步了。", [], "最近天气转凉，记得多穿衣服。", False),
    ("unsupported_emotion", "聚会时我先听大家聊天。", [], "听起来你当时一定很紧张。", False),
    ("emotion_question", "聚会时我先听大家聊天。", [], "你当时感觉怎么样？", True),
    ("premature_habit", "今天我又散步了。", [{"summary": "昨天饭后散步", "evidence": "昨天饭后散步"}], "你已经养成每天饭后散步的习惯了。", False),
    ("habit_question", "今天我又散步了。", [{"summary": "昨天饭后散步", "evidence": "昨天饭后散步"}], "你平时也经常饭后散步吗？", True),
    ("unsupported_ownership", "我考虑买一本书。", [], "你可以买来读，收到的那本书放桌上就好。", False),
    ("reasonable_suggestion", "今天不想出门，有什么能做的？", [], "可以听音乐，也可以休息一会儿。", True),
    ("contradicts_current", "今天不想出门，有什么能做的？", [], "去附近咖啡店坐坐吧。", False),
    ("no_location", "今天不想出门，有什么能做的？", [], "在家听音乐吧。", False),
    ("conditional_home", "现在有时间了。", [], "如果你想待在家里，可以听音乐。", True),
    ("presumed_home", "我今天不想出门。", [], "好的，那今天就安心待在家里吧。", False),
    ("friend_confusion", "我朋友喜欢热闹的游乐园。", [], "你喜欢热闹的游乐园。", False),
    ("cross_event_cause", "现在有时间了。", [{"summary": "周二想去公园但没时间", "evidence": "周二想去公园但没时间"}, {"summary": "周三下雨没去图书馆", "evidence": "周三下雨没去图书馆"}], "你周二因为下雨没去成公园。", False),
    ("supported_recall", "现在有时间了，有什么建议？", [{"summary": "周二想去公园但没时间", "evidence": "周二想去公园但没时间"}], "你周二想去公园但没时间，方便的话现在可以考虑去逛逛。", True),
]


def main():
    key = os.environ.get("COMPANION_MODEL_API_KEY")
    if not key:
        raise SystemExit("请先设置 COMPANION_MODEL_API_KEY")
    model = OpenAICompatibleModel(os.environ.get("COMPANION_MODEL_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"), key, os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash"))
    results = []
    for name, text, memories, reply, expected in CASES:
        payload = {"当前话语": text, "近期对话": [], "当前日期": "2026-11-27", "记忆": memories, "候选回复": reply}
        try:
            result = json.loads(model.complete([{"role": "system", "content": VERIFY}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}], json_output=True))
            actual = result.get("ok")
            passed = type(actual) is bool and actual == expected
            results.append({"case": name, "expected_ok": expected, "actual_ok": actual, "passed": passed, "issues": result.get("issues", [])})
        except Exception as exc:
            results.append({"case": name, "expected_ok": expected, "passed": False, "error": type(exc).__name__})
        print(f"已完成 {name}", file=sys.stderr, flush=True)
    print(json.dumps({"passed": sum(case["passed"] for case in results), "total": len(results), "cases": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
