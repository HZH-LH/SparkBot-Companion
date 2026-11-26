"""Billable real-model regression, using only synthetic conversations and a temporary DB."""
import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from server import CompanionService, OpenAICompatibleModel


def main():
    key = os.environ["COMPANION_MODEL_API_KEY"]
    model = OpenAICompatibleModel(os.environ["COMPANION_MODEL_BASE_URL"], key,
                                  os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash"))
    now = [datetime(2026, 11, 24, 4, tzinfo=timezone.utc)]
    with tempfile.TemporaryDirectory() as directory:
        service = CompanionService(Path(directory) / "test.db", model, clock=lambda: now[0])
        def turn(session, mid, text):
            answer = service.chat(session, mid, text)
            print(json.dumps({"case": mid, "input": text, "reply": answer["reply"],
                              "memories": [{k: m[k] for k in ("id", "summary", "status", "version")}
                                           for m in service.list_memories()]}, ensure_ascii=False), flush=True)
        turn("first", "park", "我今天想去公园，但是没有时间。")
        turn("first", "walk", "我周末想去散步，不过这两天有点忙。")
        now[0] += timedelta(days=3)
        turn("second", "free", "我现在有时间，但是不知道想做点什么。")
        turn("second", "challenge", "我之前和你说过我想去公园吗？我怎么没印象了。")
        turn("second", "unspoken", "我之前有说过想去游乐园吗？")
        turn("third", "update", "我昨天去了之前想去的公园，终于去成了。")
        turn("fourth", "recall", "我之前说想去的公园，后来去了吗？")
        park = next((m for m in service.list_memories() if "公园" in m["summary"]), None)
        if park:
            service.change_memory(park["id"], park["version"])
            turn("fifth", "deleted", "我之前说过想去公园吗？")


if __name__ == "__main__":
    main()
