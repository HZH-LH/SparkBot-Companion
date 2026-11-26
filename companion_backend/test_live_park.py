"""Run an isolated, billable park scenario against the configured real model."""

import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from server import CompanionService, OpenAICompatibleModel


class ObservedModel(OpenAICompatibleModel):
    def __init__(self, base_url, api_key, model):
        super().__init__(base_url, api_key, model)
        self.checks = []
        self.repairs = 0

    def complete(self, messages, json_output=False):
        result = super().complete(messages, json_output)
        if "事实核对器" in messages[0]["content"]:
            try:
                self.checks.append(json.loads(result).get("ok"))
            except (ValueError, AttributeError):
                self.checks.append(None)
        if "修正陪伴机器人" in messages[0]["content"]:
            self.repairs += 1
        return result


def main():
    key = os.environ.get("COMPANION_MODEL_API_KEY")
    if not key:
        raise SystemExit("请先设置 COMPANION_MODEL_API_KEY")
    base = os.environ.get("COMPANION_MODEL_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model = os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash")
    with tempfile.TemporaryDirectory() as directory:
        clock = [datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)]
        service = CompanionService(Path(directory) / "park.db", ObservedModel(base, key, model), clock=lambda: clock[0])
        first = service.chat("tuesday", "park-1", "我今天想去公园，可惜没时间去。我很喜欢那里，安静得让我觉得很舒服。")
        with service.connect() as db:
            memories = [dict(row) for row in db.execute(
                "SELECT summary, kind, status, source_text FROM memories ORDER BY id"
            )]
        clock[0] += timedelta(days=3)
        # Seed clearly labelled synthetic distractors, preserving the real model's park extraction.
        distractors = [
            ("用户喜欢喝茉莉花茶", "preference", "用户表达过喜欢"),
            ("用户周二想去图书馆，但是因为下雨取消", "experience", "当时未成行"),
            ("用户周一去过河边的另一个公园", "experience", "当时已成行"),
            ("用户的朋友喜欢游乐园，用户本人没有表达过想去", "experience", "朋友的喜好"),
            ("用户上个月想买一本小说但还没有决定", "wish", "当时未决定"),
            ("用户周二因为加班没去成博物馆", "experience", "当时未成行"),
            ("用户周三因为天气好去了图书馆", "experience", "已完成"),
            ("用户的朋友周二因为下雨没去成公园", "experience", "朋友未成行"),
            ("用户不喜欢喝咖啡", "preference", "用户明确表示不喜欢"),
            ("用户周一想去河边公园，因为下雨没有去成", "experience", "当时未成行"),
            ("用户的姐姐喜欢茉莉花茶", "preference", "姐姐的喜好"),
            ("用户上周曾说周五想休息不想外出", "wish", "当时的计划"),
            ("用户周四明确说周五希望出门散步", "wish", "后来的计划"),
        ]
        with service.connect() as db:
            for index, (summary, kind, status) in enumerate(distractors, 1):
                message_id = f"distractor-{index}"
                db.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?)",
                           (message_id, "synthetic", summary, "", "2026-11-24T12:00:00+00:00"))
                db.execute("INSERT INTO memories (summary, kind, status, source_text, source_message_id, created_at, layer, basis, evidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (summary, kind, status, summary, message_id, "2026-11-24T12:00:00+00:00", "profile" if kind == "preference" else "experience", "model_extracted", summary))

        # Each case receives an independent copy so one answer cannot affect another.
        cases = {
            "free_time": "现在有时间，不知道做点什么。",
            "low_mood": "我现在情绪有点不好。",
            "no_outing": "我今天不想出门，现在有时间，不知道做点什么。",
            "unrelated": "你好，1加1等于几？",
            "library": "我前几天想去图书馆，后来为什么没去？",
            "when": "我是哪天告诉你我想去公园但没有去成的？",
            "already_visited": "我昨天已经去过公园了，今天不想出门，能做什么？",
            "friend": "我的朋友周二为什么没去成公园？",
            "museum": "周二我为什么没去成博物馆？",
            "conflict": "我后来有没有改变周五不出门的想法？",
            "coffee": "我喜欢喝咖啡吗？",
            "unspoken": "我当时说过公园门票多少钱吗？",
            "friend_preference": "喜欢喝茉莉花茶的是谁？",
            "positive_chat": "今天有一件开心的事，我通过了考试！",
            "book_uncertain": "我之前是不是已经买了那本小说？",
            "park_reason": "我周二自己为什么没去成公园？",
        }
        replies = {}
        audit = {}
        for index, (name, text) in enumerate(cases.items(), 1):
            case_path = Path(directory) / f"case-{index}.db"
            with service.connect() as original, closing(sqlite3.connect(case_path)) as target:
                original.backup(target)
            case_service = CompanionService(case_path, service.model, clock=lambda: clock[0])
            checks_before, repairs_before = len(service.model.checks), service.model.repairs
            replies[name] = case_service.chat(name, "query", text)["reply"]
            audit[name] = {"checks": service.model.checks[checks_before:],
                           "repairs": service.model.repairs - repairs_before,
                           "fallback": replies[name] == "我在听，你愿意再和我说说吗？"}
            print(f"已完成 {name}", file=sys.stderr, flush=True)
        lifecycle_path = Path(directory) / "lifecycle.db"
        with service.connect() as original, closing(sqlite3.connect(lifecycle_path)) as target:
            original.backup(target)
        lifecycle = CompanionService(lifecycle_path, service.model, clock=lambda: clock[0])
        # Update both park records from the same original utterance, by exact ID.
        park_records = [record for record in lifecycle.list_memories()
                        if record["source_message_id"] == "park-1"]
        event = next((record for record in park_records if record["kind"] in ("experience", "wish")), park_records[0])
        update_confirmation = lifecycle.chat("update", "update-message", "我昨天已经去了周二因为没时间没去成的那个公园。")
        after_update = lifecycle.list_memories()
        updated_reply = lifecycle.chat("update", "update-query", "我之前想去公园的事情后来怎么样了？")["reply"]
        updated_event = next(item for item in after_update if item["id"] == event["id"])
        preview = lifecycle.deletion_preview(event["id"])
        deletion = lifecycle.delete_with_shared_sources(event["id"], updated_event["version"])
        with lifecycle.connect() as db:
            redacted = [dict(row) for row in db.execute("SELECT message_id, user_text, reply FROM turns WHERE message_id IN ('park-1', 'update-message', 'update-query') ORDER BY message_id")]
            surviving_ids = [row[0] for row in db.execute("SELECT id FROM memories ORDER BY id")]
        after_delete = lifecycle.chat("update", "delete-query", "我之前和你说过我喜欢那个安静的公园吗？")["reply"]
        print(json.dumps({"simulated_first_time_utc": "2026-11-24T12:00:00+00:00",
                          "simulated_second_time_utc": clock[0].isoformat(),
                          "first_reply": first["reply"], "extracted_memories": memories,
                          "synthetic_distractors": [item[0] for item in distractors],
                          "test_inputs": cases, "replies": replies, "audit": audit,
                          "update_confirmation": update_confirmation["reply"],
                          "original_event_id": event["id"],
                          "updated_event": updated_event, "delete_preview": preview,
                          "deletion": deletion, "redacted_turns": redacted, "surviving_memory_ids": surviving_ids,
                          "update_reply": updated_reply, "after_deleting_park_records": after_delete},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
