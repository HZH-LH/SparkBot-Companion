"""Compare three-layer behavior using synthetic data and a real, billable model."""

import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from server import CompanionService, OpenAICompatibleModel


class TracedModel(OpenAICompatibleModel):
    def __init__(self, *args):
        super().__init__(*args)
        self.selections = []
        self.audit = []

    def complete(self, messages, json_output=False):
        result = super().complete(messages, json_output)
        if "记忆检索器" in messages[0]["content"]:
            request = json.loads(messages[-1]["content"])
            self.selections.append({"candidates": {key: [item["id"] for item in request[key]]
                                                  for key in ("长期了解", "近期近况", "较早经历")},
                                    "selected": json.loads(result).get("ids")})
        elif "事实核对器" in messages[0]["content"]:
            self.audit.append({"stage": "verify", "input": json.loads(messages[-1]["content"]), "output": result})
        elif "修正陪伴机器人" in messages[0]["content"]:
            self.audit.append({"stage": "repair", "output": result})
        elif "核对复审员" in messages[0]["content"]:
            self.audit.append({"stage": "challenge", "output": result})
        elif "只根据用户当前一句话" in messages[0]["content"]:
            self.audit.append({"stage": "safe", "output": result})
        return result


def main():
    key = os.environ.get("COMPANION_MODEL_API_KEY")
    if not key:
        raise SystemExit("请先设置 COMPANION_MODEL_API_KEY")
    base = os.environ.get("COMPANION_MODEL_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model = TracedModel(base, key, os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash"))
    now = datetime(2026, 11, 27, 12, tzinfo=timezone.utc)
    with tempfile.TemporaryDirectory() as directory:
        service = CompanionService(Path(directory) / "base.db", model, clock=lambda: now)
        entries = [
            (1, "用户明确说通常喜欢安静的地方", "preference", "profile", "2026-09-01T12:00:00+00:00"),
            (2, "用户周二想去公园但因为没有时间没有去成", "experience", "experience", "2026-11-24T12:00:00+00:00"),
            (3, "用户说心情不好时希望先倾听，不要马上给建议", "interaction_preference", "profile", "2026-10-01T12:00:00+00:00"),
            (4, "用户两个月前学过烘焙", "experience", "experience", "2026-09-20T12:00:00+00:00"),
            (5, "用户朋友喜欢热闹的游乐园", "experience", "experience", "2026-11-23T12:00:00+00:00"),
        ]
        with service.connect() as db:
            for ident, summary, kind, layer, when in entries:
                mid = f"seed-{ident}"
                db.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?)", (mid, "seed", summary, "", when))
                db.execute("INSERT INTO memories (id,summary,kind,status,source_text,source_message_id,created_at,layer,basis,evidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (ident, summary, kind, "用户自述", summary, mid, when, layer, "model_extracted", summary))
                db.execute("INSERT INTO memory_origins VALUES (?, ?)", (ident, mid))
        cases = [
            ("combined", [], "现在有时间，不知道做什么。"),
            ("without_profile", [1], "现在有时间，不知道做什么。"),
            ("without_recent", [2], "现在有时间，不知道做什么。"),
            ("current_override", [], "我今天想去热闹的地方，不想安静待着，有什么建议？"),
            ("emotional_preference", [], "心情有点不好，先听我说说，别急着给建议。"),
            ("new_requirement", [], "我今天不想出门，现在有空可以做什么？"),
            ("old_experience", [], "我两个月前学过什么？"),
            ("unrelated", [], "1加1等于几？"),
        ]
        output = {}
        for index, (name, remove, text) in enumerate(cases):
            if len(sys.argv) > 1 and name not in sys.argv[1:]:
                continue
            path = Path(directory) / f"case-{index}.db"
            with service.connect() as original, closing(sqlite3.connect(path)) as target:
                original.backup(target)
            variant = CompanionService(path, model, clock=lambda: now)
            with variant.connect() as db:
                for ident in remove:
                    db.execute("DELETE FROM memory_origins WHERE memory_id=?", (ident,))
                    db.execute("DELETE FROM memories WHERE id=?", (ident,))
            before = len(model.selections)
            audit_before = len(model.audit)
            reply = variant.chat(name, "query", text)["reply"]
            output[name] = {"input": text, "reply": reply, "retrieval": model.selections[before:], "audit": model.audit[audit_before:]}
            print(f"已完成 {name}", file=sys.stderr, flush=True)
        if len(sys.argv) == 1 or "current_conversation" in sys.argv[1:]:
            path = Path(directory) / "conversation.db"
            with service.connect() as original, closing(sqlite3.connect(path)) as target:
                original.backup(target)
            variant = CompanionService(path, model, clock=lambda: now)
            first = variant.chat("same-session", "first", "我今天不想出门。")
            before = len(model.selections)
            second = variant.chat("same-session", "second", "那现在有什么建议？")
            output["current_conversation"] = {"first_input": "我今天不想出门。", "first_reply": first["reply"],
                                              "input": "那现在有什么建议？", "reply": second["reply"],
                                              "retrieval": model.selections[before:]}
        print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
