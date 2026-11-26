"""Probe real-model extraction of explicit and one-off personal statements."""

import json
import os
import sys
import tempfile
from pathlib import Path

from server import CompanionService, OpenAICompatibleModel


def main():
    key = os.environ.get("COMPANION_MODEL_API_KEY")
    if not key:
        raise SystemExit("请先设置 COMPANION_MODEL_API_KEY")
    base = os.environ.get("COMPANION_MODEL_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model = OpenAICompatibleModel(base, key, os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash"))
    cases = {
        "self_habit": "我通常每天晚饭后都去散步。",
        "one_off": "我今天晚饭后去散步了。",
        "friend": "我的朋友小林性格很外向。",
        "self_description": "我觉得自己和陌生人相处时有点慢热。",
        "temporary_preference": "我今天只想安静待着，不想和人聊天。",
        "friend_habit": "我朋友每天晚饭后都会散步。",
        "uncertain_personality": "我今天先听同学说话，不确定自己是不是慢热。",
        "explicit_preference": "我一直很喜欢在安静的地方看书。",
    }
    results = {}
    with tempfile.TemporaryDirectory() as directory:
        for name, text in cases.items():
            service = CompanionService(Path(directory) / f"{name}.db", model)
            reply = service.chat(name, "turn-1", text)["reply"]
            results[name] = {"input": text, "reply": reply, "memories": service.list_memories()}
            print(f"已完成 {name}", file=sys.stderr, flush=True)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
