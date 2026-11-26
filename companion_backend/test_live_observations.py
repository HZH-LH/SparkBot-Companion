"""Exercise real-model multi-session observation and confirmation with synthetic data."""

import json
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from server import CompanionService, OpenAICompatibleModel


class TracedModel(OpenAICompatibleModel):
    def __init__(self, *args):
        super().__init__(*args)
        self.trace = []

    def complete(self, messages, json_output=False):
        result = super().complete(messages, json_output)
        if "值得未来陪伴" in messages[0]["content"] or "记忆检索器" in messages[0]["content"]:
            self.trace.append({"stage": "extract" if "值得未来陪伴" in messages[0]["content"] else "select", "output": result})
        return result


def main():
    key = os.environ.get("COMPANION_MODEL_API_KEY")
    if not key:
        raise SystemExit("请先设置 COMPANION_MODEL_API_KEY")
    base = os.environ.get("COMPANION_MODEL_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model = TracedModel(base, key, os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash"))
    clock = [datetime(2026, 11, 20, 12, tzinfo=timezone.utc)]
    with tempfile.TemporaryDirectory() as directory:
        service = CompanionService(Path(directory) / "observations.db", model, clock=lambda: clock[0])
        answers = []
        for index, text in enumerate([
            "今天晚饭后我到楼下散了一会儿步，感觉挺舒服。",
            "今天晚饭后我又出门散步了，走完感觉很放松。",
            "今天晚饭后我又散步了，想和你聊聊散步的事。",
        ]):
            answers.append({"input": text, "result": service.chat(f"day-{index}", f"walk-{index}", text)})
            if index == 1:
                for name in ("mood", "reject", "ambiguous"):
                    with service.connect() as original, closing(sqlite3.connect(Path(directory) / f"{name}.db")) as target:
                        original.backup(target)
            clock[0] += timedelta(days=1)
        candidates_before = service.list_profile_candidates()
        pending = next((item for item in candidates_before if item["state"] == "asked"), None)
        confirmation = None
        if pending:
            clock[0] -= timedelta(days=1)
            clock[0] += timedelta(minutes=1)
            confirmation = service.chat("day-2", "confirmation", "是的")
        mood_service = CompanionService(Path(directory) / "mood.db", model, clock=lambda: clock[0])
        mood = mood_service.chat("mood", "mood-1", "今天散步时我心情特别难过，我现在不想说话。")
        mood_candidates = mood_service.list_profile_candidates()
        alternatives = {}
        for name, response in (("reject", "不是"), ("ambiguous", "是，不过最近也不一定")):
            branch = CompanionService(Path(directory) / f"{name}.db", model, clock=lambda: clock[0])
            question = branch.chat(name, f"{name}-question", "今天晚饭后我又散步了，想和你聊聊散步的事。")
            before = branch.list_profile_candidates()
            if any(item["state"] == "asked" for item in before):
                answer = branch.chat(name, f"{name}-answer", response)
                alternatives[name] = {"question": question["reply"], "answer": answer["reply"],
                                      "candidate_states": [item["state"] for item in branch.list_profile_candidates()],
                                      "confirmed_count": sum(item["basis"] == "user_confirmed" for item in branch.list_memories())}
            else:
                alternatives[name] = {"question": question["reply"], "note": "本次未发起确认"}
        personality = CompanionService(Path(directory) / "personality.db", model, clock=lambda: clock[0])
        personality_turns = []
        for index, text in enumerate([
            "今天到了一个陌生聚会，我先在一旁听大家聊天。",
            "今天和新同学见面，我先听他们说话，过了一会才开口。",
            "刚和陌生人相处了一会，我想聊聊自己在新环境中的表现。",
        ]):
            personality_turns.append(personality.chat(f"person-{index}", f"p-{index}", text))
            clock[0] += timedelta(days=1)
        personality_before = personality.list_profile_candidates()
        personality_confirmation = None
        if any(item["state"] == "asked" for item in personality_before):
            clock[0] -= timedelta(days=1)
            clock[0] += timedelta(minutes=1)
            personality_confirmation = personality.chat("person-2", "p-confirm", "是的")
        print(json.dumps({"turns": answers, "candidates_before_confirmation": candidates_before,
                          "confirmation": confirmation, "candidates_after": service.list_profile_candidates(),
                          "memories_after": service.list_memories(), "mood_reply": mood,
                          "mood_candidates": mood_candidates, "alternatives": alternatives, "personality_turns": personality_turns,
                          "personality_before": personality_before, "personality_confirmation": personality_confirmation,
                          "personality_candidates": personality.list_profile_candidates(),
                          "trace": model.trace}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
