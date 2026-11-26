import json
import io
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

from server import CompanionService, ModelError, OpenAICompatibleModel, asserts_current_home, asserts_unmentioned_state, correct_week_reference, describe_memory_time, make_handler, safe_fallback


class ScriptedModel:
    def __init__(self):
        self.calls = []
        self.fail_extract = False
        self.next_updates = []
        self.verdicts = []

    def complete(self, messages, json_output=False):
        self.calls.append((messages, json_output))
        if json_output:
            if "观察候选提取器" in messages[0]["content"]:
                return '{"observations": []}'
            if "记忆检索器" in messages[0]["content"]:
                data = json.loads(messages[-1]["content"])
                items = data["长期了解"] + data["近期近况"] + data["较早经历"]
                return json.dumps({"ids": [item["id"] for item in items[:6]]})
            if "事实核对器" in messages[0]["content"]:
                if self.verdicts:
                    return json.dumps(self.verdicts.pop(0), ensure_ascii=False)
                return '{"ok": true}'
            if "核对复审员" in messages[0]["content"]:
                return '{"ok": false, "issues": ["原问题仍然存在"]}'
            if self.fail_extract:
                raise ModelError("test failure")
            if self.next_updates:
                updates, self.next_updates = self.next_updates, []
                return json.dumps({"memories": [], "updates": updates}, ensure_ascii=False)
            if "公园" in json.loads(messages[-1]["content"])["用户原话"]:
                return json.dumps({"memories": [{"summary": "用户想去公园但当时没时间，喜欢那里的安静", "kind": "wish", "status": "当时未完成"}]}, ensure_ascii=False)
            return '{"memories": []}'
        if "修正陪伴机器人" in messages[0]["content"]:
            return "听起来你想放松一下，要不要休息一会儿？"
        memory_context = messages[1]["content"]
        if "公园" in memory_context:
            return "你之前想去公园走走，后来去了吗？现在有空的话可以考虑去逛逛。"
        return "听起来你很喜欢那里，希望之后能有时间去。"


class CompanionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "test.db"
        self.model = ScriptedModel()
        self.service = CompanionService(self.path, self.model)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.service, "test-token"))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/api/chat"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def post(self, payload, token="test-token"):
        request = urllib.request.Request(self.url, json.dumps(payload, ensure_ascii=False).encode(),
            {"Content-Type": "application/json", "Authorization": "Bearer " + token}, method="POST")
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.load(response)

    def test_park_across_sessions_and_idempotency(self):
        first = {"session_id": "tuesday", "message_id": "1", "text": "我今天想去公园，可惜没时间，我很喜欢那里安静的感觉。"}
        second = {"session_id": "friday", "message_id": "2", "text": "现在有时间，不知道做点什么。"}
        self.post(first)
        result = self.post(second)
        self.assertIn("公园", result["reply"])
        self.assertTrue(any("用户想去公园" in str(call) for call in self.model.calls))
        self.assertEqual(result, self.post(second))
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM turns").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 1)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post({**second, "text": "不同的内容"})
        self.assertEqual(error.exception.code, 400)

    def test_provider_http_error_exposes_code_without_secret_or_response_message(self):
        body = json.dumps({"error":{"code":"AccessDenied.Unpurchased","message":"sensitive-example"}}).encode()
        error = urllib.error.HTTPError("https://example.test", 403, "Forbidden", {}, io.BytesIO(body))
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(ModelError) as caught:
                OpenAICompatibleModel("https://example.test", "private-key-example", "model").complete([{"role":"user","content":"hello"}])
        self.assertIn("HTTP 403", str(caught.exception))
        self.assertIn("AccessDenied.Unpurchased", str(caught.exception))
        self.assertNotIn("private-key-example", str(caught.exception))
        self.assertNotIn("sensitive-example", str(caught.exception))

    def test_safe_fallback_does_not_invent_sadness(self):
        self.assertIn("难过", safe_fallback("我有点难过，但现在不想出门。"))
        self.assertNotIn("难过", safe_fallback("我不难过"))
        self.assertNotIn("难过", safe_fallback("我朋友很难过"))

    def test_observation_time_needs_evidence_from_both_turns(self):
        from server import observation_time_supported
        prior = "今天晚饭后我散了步。"
        self.assertTrue(observation_time_supported("可能会散步", prior, "今天我又散步了。"))
        self.assertFalse(observation_time_supported("可能会在晚饭后或下午散步", prior, "今天我又散步了。"))
        self.assertFalse(observation_time_supported("晚饭后可能散步", prior, "今天我又散步了。"))
        self.assertTrue(observation_time_supported("晚饭后可能散步", prior, "今天晚饭后我又散步了。"))

    def test_semantic_status_requires_device_token(self):
        url = self.url.replace("/api/chat", "/api/semantic-status")
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(url, timeout=5)
        self.assertEqual(error.exception.code, 401)
        req = urllib.request.Request(url, headers={"Authorization":"Bearer test-token"})
        with urllib.request.urlopen(req,timeout=5) as response:
            self.assertEqual(json.load(response), {"enabled":False})

    def test_conditional_or_question_is_not_a_claim(self):
        self.assertFalse(asserts_unmentioned_state("如果不想走动，我们可以先坐一会儿。", "不想走动"))
        self.assertFalse(asserts_unmentioned_state("你现在不想走动吗？", "不想走动"))
        self.assertTrue(asserts_unmentioned_state("既然你暂时不想走动，那就休息吧。", "不想走动"))
        self.assertFalse(asserts_current_home("如果你现在在家，可以听点音乐。"))
        self.assertFalse(asserts_current_home("你现在在家吗？"))
        self.assertFalse(asserts_current_home("不想出门的话，在家可以听音乐。"))
        self.assertTrue(asserts_current_home("你现在在家，所以可以听音乐。"))

    def test_relevant_memory_is_optional_for_a_natural_reply(self):
        class NoRecall(ScriptedModel):
            def complete(self, messages, json_output=False):
                if json_output and "记忆检索器" in messages[0]["content"]:
                    self.calls.append((messages, json_output))
                    return '{"ids": []}'
                if not json_output and messages[0]["content"].startswith("你是温暖自然"):
                    self.calls.append((messages, json_output))
                    return "有空的话，可以先放松一会儿。你现在想动一动，还是安静待着？"
                return super().complete(messages, json_output)
        model = NoRecall()
        service = CompanionService(Path(self.tmp.name)/"optional.db", model)
        service.chat("a", "wish", "我想去公园，但没有时间。")
        result = service.chat("b", "free", "我现在有时间，不知道做什么。")
        self.assertNotIn("公园", result["reply"])
        self.assertIn("放松", result["reply"])

    def test_listening_request_does_not_trigger_profile_question(self):
        class PushySelector(ScriptedModel):
            def complete(self, messages, json_output=False):
                if json_output and "记忆检索器" in messages[0]["content"]:
                    data=json.loads(messages[-1]["content"])
                    options=data["待确认观察"]
                    return json.dumps({"ids":[], "ask_candidate_id":options[0]["id"] if options else None})
                if not json_output and messages[0]["content"].startswith("你是温暖自然"):
                    return "我在听，慢慢说。"
                return super().complete(messages,json_output)
        model=PushySelector(); service=CompanionService(Path(self.tmp.name)/"listening.db",model)
        service.chat("a","seed","我想去公园。")
        with service.connect() as db:
            db.execute("INSERT INTO profile_candidates(kind,summary,state,created_at,creation_message_id) VALUES('habit','晚饭后可能散步','ready','2026-11-24T12:00:00+00:00','seed')")
        reply=service.chat("b","listening","我有点难过，只想让你听我说，先别给建议。")
        self.assertEqual(reply["reply"],"我在听，慢慢说。")
        with service.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM pending_confirmations").fetchone()[0],0)

    def test_extraction_overlaps_reply_and_commits_once(self):
        class OverlapModel(ScriptedModel):
            def __init__(self):
                super().__init__()
                self.extract_started = threading.Event()
                self.reply_started = threading.Event()
            def complete(self, messages, json_output=False):
                if json_output and "值得未来陪伴" in messages[0]["content"]:
                    self.extract_started.set()
                    if not self.reply_started.wait(3):
                        raise AssertionError("reply did not overlap extraction")
                elif not json_output and messages[0]["content"].startswith("你是温暖自然"):
                    if not self.extract_started.wait(3):
                        raise AssertionError("extraction did not overlap reply")
                    self.reply_started.set()
                return super().complete(messages, json_output)
        model = OverlapModel()
        service = CompanionService(self.path, model, parallel_extraction=True)
        first = service.chat("overlap", "parallel-1", "我今天想去公园")
        self.assertEqual(service.chat("overlap", "parallel-1", "我今天想去公园"), first)
        self.assertEqual(len(service.list_memories()), 1)
        self.assertTrue(model.extract_started.is_set() and model.reply_started.is_set())

    def test_observation_inference_overlaps_verification_without_losing_evidence(self):
        class ObservationOverlap(ScriptedModel):
            def __init__(self):
                super().__init__()
                self.extracted=threading.Event(); self.inferring=threading.Event(); self.verifying=threading.Event()
            def complete(self,messages,json_output=False):
                system=messages[0]["content"]
                if json_output and "值得未来陪伴" in system:
                    data=json.loads(messages[-1]["content"]); text=data["用户原话"]
                    payload={"memories":[{"summary":text,"kind":"experience","status":"已发生","evidence":text}],"observations":[]}
                    if "又" in text: self.extracted.set()
                    return json.dumps(payload,ensure_ascii=False)
                if not json_output and system.startswith("你是温暖自然"):
                    if "又" in messages[-1]["content"]:
                        if not self.extracted.wait(2): raise AssertionError("extraction did not finish")
                        time.sleep(0.03)
                    return "听起来不错。"
                if json_output and "观察候选提取器" in system:
                    data=json.loads(messages[-1]["content"]); prior=data["过去不同交流的原话"][0]
                    self.inferring.set()
                    if not self.verifying.wait(2): raise AssertionError("verification did not overlap")
                    return json.dumps({"observations":[{"subject":"user", "kind":"habit","summary":"晚饭后可能散步", "from_memory_id":prior["id"],
                        "prior_quote":prior["source_text"],"current_quote":data["当前用户原话"]}]},ensure_ascii=False)
                if json_output and "事实核对器" in system and "又" in messages[-1]["content"]:
                    self.verifying.set()
                    if not self.inferring.wait(2): raise AssertionError("inference did not overlap")
                    return '{"ok":true}'
                return super().complete(messages,json_output)
        model=ObservationOverlap(); service=CompanionService(Path(self.tmp.name)/"observe-overlap.db",model,parallel_observation=True)
        service.chat("first","o1","我晚饭后散步了。")
        service.chat("second","o2","我今天晚饭后又散步了。")
        self.assertTrue(model.inferring.is_set() and model.verifying.is_set())
        candidates=service.list_profile_candidates()
        self.assertEqual(len(candidates),1)
        self.assertEqual(len(candidates[0]["sources"]),2)

    def test_candidate_requires_explicit_user_subject(self):
        class SubjectModel(ScriptedModel):
            def __init__(self, subject):
                super().__init__()
                self.subject = subject
            def complete(self, messages, json_output=False):
                if json_output and "值得未来陪伴" in messages[0]["content"]:
                    data = json.loads(messages[-1]["content"])
                    text, prior = data["用户原话"], data["既有经历原话"]
                    observations = []
                    if prior:
                        observation = {"kind": "habit", "summary": "可能散步", "from_memory_id": prior[0]["id"],
                                       "prior_quote": prior[0]["source_text"], "current_quote": text}
                        if self.subject is not None:
                            observation["subject"] = self.subject
                        observations.append(observation)
                    return json.dumps({"memories": [{"summary": text, "kind": "experience", "status": "已发生", "evidence": text}],
                                       "observations": observations}, ensure_ascii=False)
                return super().complete(messages, json_output)
        for subject, expected in [(None, 0), ("friend", 0), ("user", 1)]:
            with self.subTest(subject=subject):
                service = CompanionService(Path(self.tmp.name) / f"subject-{subject}.db", SubjectModel(subject))
                service.chat("first", "s1", "晚饭后散步了")
                service.chat("second", "s2", "今天又散步了")
                self.assertEqual(len(service.list_profile_candidates()), expected)

    def test_parallel_observation_matches_serial_with_frozen_model_outputs(self):
        class FixedModel(ScriptedModel):
            def complete(self, messages, json_output=False):
                system = messages[0]["content"]
                if json_output and "值得未来陪伴" in system:
                    text = json.loads(messages[-1]["content"])["用户原话"]
                    return json.dumps({"memories": [{"summary": text, "kind": "experience", "status": "已发生", "evidence": text}],
                                       "observations": []}, ensure_ascii=False)
                if json_output and "观察候选提取器" in system:
                    data = json.loads(messages[-1]["content"]); prior = data["过去不同交流的原话"][0]
                    return json.dumps({"observations": [{"subject": "user", "kind": "habit", "summary": "晚饭后可能散步",
                            "from_memory_id": prior["id"], "prior_quote": prior["source_text"],
                            "current_quote": data["当前用户原话"]}]}, ensure_ascii=False)
                if not json_output and system.startswith("你是温暖自然"):
                    time.sleep(0.05)
                    return "我在听，你今天散步感觉怎么样？"
                return super().complete(messages, json_output)
        clock = [datetime(2026, 11, 20, 12, tzinfo=timezone.utc)]
        outputs = []
        for parallel in (False, True):
            clock[0] = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
            service = CompanionService(Path(self.tmp.name) / f"parity-{parallel}.db", FixedModel(),
                                       clock=lambda: clock[0], parallel_observation=parallel)
            service.chat("one", "one", "晚饭后我散步了。")
            clock[0] += timedelta(days=1)
            reply = service.chat("two", "two", "今天晚饭后我又散步了。")
            outputs.append((reply, service.list_memories(), service.list_profile_candidates()))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(len(outputs[0][2]), 1)

    def test_speculative_observation_does_not_commit_when_verification_fails(self):
        class FailingVerifier(ScriptedModel):
            def __init__(self):
                super().__init__()
                self.inferred = threading.Event()
            def complete(self, messages, json_output=False):
                system = messages[0]['content']
                if json_output and '值得未来陪伴' in system:
                    text = json.loads(messages[-1]['content'])['用户原话']
                    return json.dumps({'memories': [{'summary': text, 'kind': 'experience', 'status': '已发生', 'evidence': text}],
                                       'observations': []}, ensure_ascii=False)
                if json_output and '观察候选提取器' in system:
                    self.inferred.set()
                    return '{"observations": []}'
                if json_output and '事实核对器' in system and '又' in messages[-1]['content']:
                    if not self.inferred.wait(2): raise AssertionError('inference did not start')
                    raise ModelError('verification failure')
                if not json_output and system.startswith('你是温暖自然'):
                    return '我在听。'
                return super().complete(messages, json_output)
        model = FailingVerifier()
        service = CompanionService(Path(self.tmp.name) / 'observe-failure.db', model, parallel_observation=True)
        service.chat('one', 'one', '我今天晚饭后散步了。')
        with self.assertRaises(ModelError):
            service.chat('two', 'two', '我今天晚饭后又散步了。')
        self.assertTrue(model.inferred.is_set())
        self.assertEqual(len(service.list_memories()), 1)
        self.assertEqual(service.list_profile_candidates(), [])
        with service.connect() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM turns').fetchone()[0], 1)

    def test_unsupported_recall_purchase_and_hotline_are_repaired(self):
        class BadReplyModel(ScriptedModel):
            def __init__(self, bad):
                super().__init__()
                self.bad = bad
            def complete(self, messages, json_output=False):
                if not json_output and messages[0]["content"].startswith("你是温暖自然"):
                    self.calls.append((messages, json_output))
                    return self.bad
                return super().complete(messages, json_output)
        cases = [
            ("我不记得说过这件事", "也许你当时只是随口一提。"),
            ("不知道我后来买了吗", "所以看来你还没有买到它。"),
            ("我想伤害自己", "请拨打 400-161-9995。"),
            ("我现在不想出门", "既然你暂时不想走动，那就休息吧。"),
        ]
        for n, (user_text, bad) in enumerate(cases):
            model = BadReplyModel(bad)
            service = CompanionService(Path(self.tmp.name)/f"guard-{n}.db", model)
            result = service.chat("s", f"g-{n}", user_text)
            self.assertNotEqual(result["reply"], bad)
            self.assertTrue(any("修正陪伴机器人" in call[0][0]["content"] for call in model.calls))

    def test_quote_challenge_recovers_omitted_memory_and_rejects_false_denial(self):
        class OmittedRecall(ScriptedModel):
            def complete(self, messages, json_output=False):
                if json_output and "记忆检索器" in messages[0]["content"]:
                    self.calls.append((messages, json_output))
                    return '{"ids": []}'
                if json_output and "值得未来陪伴" in messages[0]["content"]:
                    self.calls.append((messages, json_output))
                    data = json.loads(messages[-1]["content"])
                    if data["用户原话"] == "我上个月想去海边。":
                        return json.dumps({"memories":[{"summary":"用户上个月想去海边", "kind":"wish", "status":"未知", "evidence":"我上个月想去海边"}]}, ensure_ascii=False)
                    return '{"memories": []}'
                if not json_output and messages[0]["content"].startswith("你是温暖自然"):
                    self.calls.append((messages, json_output))
                    return "抱歉，我记错了，你没有提过。"
                return super().complete(messages, json_output)
        model = OmittedRecall()
        service = CompanionService(Path(self.tmp.name)/"challenge.db", model)
        service.chat("a", "q-old", "我上个月想去海边。")
        reply = service.chat("b", "q-new", "我不记得说过想去海边，你确定吗？")
        calls = [call[0] for call in model.calls if not call[1] and call[0][0]["content"].startswith("你是温暖自然")]
        self.assertIn("我上个月想去海边", calls[-1][1]["content"])
        self.assertNotIn("我记错了", reply["reply"])

    def test_older_relevant_memory_is_searchable_beyond_recent_window(self):
        with self.service.connect() as db:
            for index in range(121):
                text = "我以前想去海风公园。" if index == 0 else f"我今天读了第{index}本书。"
                message_id = f"old-{index}"
                now = "2026-11-01T00:00:00+00:00"
                db.execute("INSERT INTO turns VALUES (?,?,?,?,?)", (message_id,"old",text,"嗯",now))
                db.execute("""INSERT INTO memories
                    (id,summary,kind,status,source_text,source_message_id,created_at,layer,basis,evidence)
                    VALUES (?,?,?,?,?,?,?,'experience','model_extracted',?)""",
                    (index+1,text,"experience","已提及",text,message_id,now,text))
                db.execute("INSERT INTO memory_origins VALUES (?,?)", (index+1,message_id))
        self.service.chat("new", "question-old", "我以前想去海风公园吗？")
        selection = next(call[0] for call in reversed(self.model.calls) if call[1] and "记忆检索器" in call[0][0]["content"])
        payload = json.loads(selection[-1]["content"])
        memories = payload["长期了解"] + payload["近期近况"] + payload["较早经历"]
        self.assertTrue(any("海风公园" in item["summary"] for item in memories))
        self.service.change_memory(1, 1)
        self.service.chat("newer", "question-deleted", "我以前想去海风公园吗？")
        selection = next(call[0] for call in reversed(self.model.calls) if call[1] and "记忆检索器" in call[0][0]["content"])
        payload = json.loads(selection[-1]["content"])
        memories = payload["长期了解"] + payload["近期近况"] + payload["较早经历"]
        self.assertFalse(any(item["id"] == 1 for item in memories))

    def test_parallel_verification_failure_rolls_back_extraction(self):
        class FailedVerification(ScriptedModel):
            def complete(self, messages, json_output=False):
                if json_output and "事实核对器" in messages[0]["content"]:
                    raise ModelError("verification unavailable")
                return super().complete(messages, json_output)
        service = CompanionService(self.path, FailedVerification(), parallel_extraction=True)
        with self.assertRaises(ModelError):
            service.chat("s", "failed-verify", "我今天想去公园")
        with service.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM turns").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 0)

    def test_extraction_failure_and_auth(self):
        payload = {"session_id": "s", "message_id": "m", "text": "我想去公园"}
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post(payload, "wrong")
        self.assertEqual(error.exception.code, 401)
        self.model.fail_extract = True
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post(payload)
        self.assertEqual(error.exception.code, 502)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM turns").fetchone()[0], 0)
        self.model.fail_extract = False
        self.post(payload)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 1)

    def test_speech_endpoints_and_auth(self):
        class FakeSpeech:
            def recognize(self, pcm):
                if pcm != b"\x01\x00\x02\x00":
                    raise ValueError()
                return "你好"
            def synthesize(self, text):
                if text != "你好":
                    raise ValueError()
                return b"\x03\x00\x04\x00"
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.service, "test-token", FakeSpeech()))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            req = urllib.request.Request(base + "/api/asr", b"\x01\x00\x02\x00", {"Authorization": "Bearer test-token"}, method="POST")
            with urllib.request.urlopen(req) as response:
                self.assertEqual(json.load(response)["text"], "你好")
            req = urllib.request.Request(base + "/api/tts", json.dumps({"text": "你好"}).encode(), {"Authorization": "Bearer test-token"}, method="POST")
            with urllib.request.urlopen(req) as response:
                self.assertEqual(response.read(), b"\x03\x00\x04\x00")
            req = urllib.request.Request(base + "/api/asr", b"\x01\x00", {"Authorization": "Bearer wrong"}, method="POST")
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(req)
            self.assertEqual(error.exception.code, 401)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_three_days_and_legacy_time(self):
        start = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
        clock = [start]
        service = CompanionService(self.path, self.model, clock=lambda: clock[0])
        service.chat("tuesday", "time-1", "今天想去公园但没有时间")
        clock[0] += timedelta(days=3)
        service.chat("friday", "time-2", "现在有时间不知道做什么")
        context = next(call[0][1]["content"] for call in self.model.calls
                       if not call[1] and "2026-11-27" in call[0][1]["content"])
        self.assertIn("2026-11-27，周五", context)
        self.assertIn('"记录日期": "2026-11-24"', context)
        self.assertIn('"星期": "周二"', context)
        self.assertIn('"距今天的日历天数": 3', context)
        self.assertEqual(describe_memory_time("invalid", clock[0])["记录日期"], None)
        self.assertEqual(describe_memory_time("2026-11-24T12:00:00", clock[0])["记录日期"], None)
        self.assertEqual(describe_memory_time("2026-12-01T12:00:00+00:00", clock[0])["记录日期"], None)
        self.assertEqual(correct_week_reference("11月24日，也就是上周二。", datetime(2026, 11, 27).date()),
                         "11月24日，也就是周二。")

    def test_explicit_update_delete_and_history_cutoff(self):
        self.post({"session_id": "s", "message_id": "m1", "text": "我想去公园"})
        memory = self.service.list_memories()[0]
        changed = self.service.change_memory(memory["id"], 1, {
            "summary": "用户后来去过公园", "kind": "experience", "status": "已完成",
            "source_text": "我昨天去了公园",
        })
        self.assertEqual(changed["version"], 2)
        with self.assertRaises(ValueError):
            self.service.change_memory(memory["id"], 1, None)
        self.post({"session_id": "s", "message_id": "m2", "text": "我最近做了什么"})
        answer_call = next(call[0] for call in reversed(self.model.calls) if not call[1])
        self.assertNotIn("我想去公园", str(answer_call))
        self.assertIn("用户后来去过公园", str(answer_call))
        self.service.change_memory(memory["id"], 2)
        self.assertEqual(self.service.list_memories(), [])
        with self.service.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memory_versions").fetchone()[0], 0)
        self.post({"session_id": "s", "message_id": "m3", "text": "你好"})
        answer_call = next(call[0] for call in reversed(self.model.calls) if not call[1])
        self.assertNotIn("公园", str(answer_call))

    def test_conversational_update_requires_exact_source(self):
        self.post({"session_id": "s", "message_id": "u1", "text": "我想去公园"})
        memory = self.service.list_memories()[0]
        self.model.next_updates = [{"id": memory["id"], "summary": "用户去了公园", "status": "已去", "evidence": "不存在的原话"}]
        self.post({"session_id": "s2", "message_id": "u2", "text": "昨天我去了那里"})
        self.assertEqual(self.service.list_memories()[0]["version"], 1)
        self.model.next_updates = [{"id": memory["id"], "summary": "用户去了公园", "status": "已去", "evidence": "昨天我去了公园"}]
        self.post({"session_id": "s2", "message_id": "u3", "text": "昨天我去了公园"})
        updated = self.service.list_memories()[0]
        self.assertEqual(updated["version"], 2)
        self.assertEqual(updated["status"], "已去")

    def test_ambiguous_free_time_does_not_update_park(self):
        self.service.chat("old", "anchor-1", "我今天想去公园，但是没有时间。")
        memory = self.service.list_memories()[0]
        self.model.next_updates = [{"id": memory["id"], "summary": "公园现在有时间", "status": "有时间", "evidence": "现在有时间"}]
        self.service.chat("new", "anchor-2", "我现在有时间，但是不知道想做点什么。")
        self.assertEqual(self.service.list_memories()[0]["version"], 1)
        self.assertEqual(self.service.list_memories()[0]["source_text"], "我今天想去公园，但是没有时间。")

    def test_original_sources_survive_updates_and_are_provided_to_model(self):
        self.service.chat("old", "source-1", "我想去公园，但是没有时间。")
        memory = self.service.list_memories()[0]
        self.model.next_updates = [{"id": memory["id"], "summary": "后来去了公园", "status": "已去", "evidence": "我后来去了公园"}]
        self.service.chat("old", "source-2", "我后来去了公园")
        self.service.chat("new", "source-3", "我之前说过想去公园吗？")
        generation = next(call[0] for call in reversed(self.model.calls) if not call[1] and call[0][0]["content"].startswith("你是温暖自然"))
        self.assertIn("我想去公园，但是没有时间。", generation[1]["content"])
        self.assertIn("我后来去了公园", generation[1]["content"])
        self.service.change_memory(memory["id"], 2)
        self.service.chat("newer", "source-4", "我之前说过想去公园吗？")
        generation = next(call[0] for call in reversed(self.model.calls) if not call[1] and call[0][0]["content"].startswith("你是温暖自然"))
        self.assertNotIn("我想去公园，但是没有时间。", generation[1]["content"])

    def test_existing_versions_restore_origin_on_restart(self):
        self.service.chat("old", "legacy-1", "我想去公园，但是没有时间。")
        memory = self.service.list_memories()[0]
        self.model.next_updates = [{"id": memory["id"], "summary": "后来去了公园", "status": "已去", "evidence": "我后来去了公园"}]
        self.service.chat("old", "legacy-2", "我后来去了公园")
        with self.service.connect() as db:
            db.execute("DELETE FROM memory_origins WHERE message_id='legacy-1'")
        reopened = CompanionService(self.path, self.model)
        reopened.chat("new", "legacy-3", "我说过想去公园吗？")
        generation = next(call[0] for call in reversed(self.model.calls) if not call[1] and call[0][0]["content"].startswith("你是温暖自然"))
        self.assertIn("我想去公园，但是没有时间。", generation[1]["content"])

    def test_memory_http_management_and_voice_delete(self):
        self.post({"session_id": "s", "message_id": "h1", "text": "我想去公园"})
        url = self.url.replace("/api/chat", "/api/memories")
        req = urllib.request.Request(url, headers={"Authorization": "Bearer test-token"})
        with urllib.request.urlopen(req) as response:
            record = json.load(response)["memories"][0]
        body = {"version": record["version"], "summary": "已经去过公园", "kind": "experience", "status": "完成", "source_text": "已经去过公园"}
        req = urllib.request.Request(url + "/" + str(record["id"]), json.dumps(body).encode(),
                                     {"Authorization": "Bearer test-token"}, method="PATCH")
        with urllib.request.urlopen(req) as response:
            self.assertEqual(json.load(response)["version"], 2)
        delete = {"session_id": "s", "message_id": "h2", "text": "忘记记忆" + str(record["id"])}
        self.assertIn("删除", self.post(delete)["reply"])
        self.assertEqual(self.post(delete)["reply"], "这条记忆已从长期记忆中删除。")
        self.assertEqual(self.service.list_memories(), [])
        self.assertIn("确认编号", self.post({"session_id": "s", "message_id": "h2b", "text": "请忘记关于公园的记忆"})["reply"])
        self.post({"session_id": "s", "message_id": "h3", "text": "我还想去公园"})
        new_record = self.service.list_memories()[0]
        self.assertGreater(new_record["id"], record["id"])
        req = urllib.request.Request(url + "/" + str(new_record["id"]),
                                     json.dumps({"version": new_record["version"]}).encode(),
                                     {"Authorization": "Bearer test-token"}, method="DELETE")
        with urllib.request.urlopen(req) as response:
            self.assertTrue(json.load(response)["deleted"])

    def test_repair_then_recheck(self):
        self.model.verdicts = [{"ok": False, "issues": ["不支持的细节"]}, {"ok": True}]
        result = self.post({"session_id": "s", "message_id": "r1", "text": "我今天很累"})
        self.assertIn("休息", result["reply"])
        self.assertNotEqual(result["reply"], "我在听，你愿意再和我说说吗？")
        self.model.verdicts = [{"ok": False, "issues": ["不支持"]}, {"ok": False, "issues": ["仍不支持"]}, {"ok": False, "issues": ["仍不支持"]}]
        result = self.post({"session_id": "s2", "message_id": "r2", "text": "我今天很累"})
        self.assertEqual(result["reply"], "我在听，你愿意再和我说说吗？")

    def test_independent_review_can_overturn_false_rejection(self):
        class ReviewModel(ScriptedModel):
            def complete(self, messages, json_output=False):
                if json_output and "核对复审员" in messages[0]["content"]:
                    return '{"ok": true, "issues": []}'
                return super().complete(messages, json_output)
        model = ReviewModel()
        model.verdicts = [{"ok": False, "issues": ["误判"]}]
        service = CompanionService(self.path, model)
        reply = service.chat("review", "review-1", "你好")["reply"]
        self.assertEqual(reply, "听起来你很喜欢那里，希望之后能有时间去。")
        self.assertFalse(any("修正陪伴机器人" in call[0][0]["content"] for call in model.calls))

    def test_known_location_and_movement_assumptions_are_repaired(self):
        class GuessingModel(ScriptedModel):
            def __init__(self, guess):
                super().__init__()
                self.guess = guess
            def complete(self, messages, json_output=False):
                if not json_output and messages[0]["content"].startswith("你是温暖自然"):
                    return self.guess
                return super().complete(messages, json_output)
        for index, guess in enumerate(("你现在在家，所以可以听音乐。", "既然不想动，那就休息吧。")):
            service = CompanionService(Path(self.tmp.name) / f"guess-{index}.db", GuessingModel(guess))
            result = service.chat("s", f"guess-{index}", "今天不想出门。")
            self.assertNotEqual(result["reply"], guess)

    def test_delete_redacts_sources_and_dependent_turns(self):
        first = {"session_id": "s", "message_id": "p1", "text": "我想去公园"}
        self.post(first)
        record = self.service.list_memories()[0]
        self.post({"session_id": "s", "message_id": "p2", "text": "我现在有空"})
        self.service.change_memory(record["id"], record["version"])
        with self.service.connect() as db:
            rows = db.execute("SELECT user_text, reply FROM turns ORDER BY rowid").fetchall()
            self.assertTrue(all("公园" not in row["user_text"] and "公园" not in row["reply"] for row in rows))
        self.assertEqual(self.post(first)["reply"], "关联内容已删除。")
        with self.assertRaises(urllib.error.HTTPError):
            self.post({**first, "text": "改过的内容"})

    def test_preview_and_delete_shared_source(self):
        self.post({"session_id": "s", "message_id": "shared", "text": "我想去公园"})
        record = self.service.list_memories()[0]
        with self.service.connect() as db:
            db.execute("INSERT INTO memories (id, summary, kind, status, source_text, source_message_id, created_at) VALUES (99, '喜欢安静', 'preference', '未知', '我想去公园', 'shared', '2026-11-24T12:00:00+00:00')")
            db.execute("INSERT INTO memory_origins VALUES (99, 'shared')")
        preview = self.service.deletion_preview(record["id"])
        self.assertEqual([item["id"] for item in preview["shared_source_memories"]], [99])
        url = self.url.replace("/api/chat", f"/api/memories/{record['id']}/deletion-preview")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": "Bearer test-token"})) as response:
            self.assertEqual(json.load(response)["shared_source_memories"][0]["id"], 99)
        deleted = self.service.delete_with_shared_sources(record["id"], record["version"])
        self.assertEqual(set(deleted["deleted_ids"]), {record["id"], 99})
        self.assertEqual(self.service.list_memories(), [])

    def test_legacy_source_backfill(self):
        path = Path(self.tmp.name) / "legacy.db"
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""CREATE TABLE turns(message_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, user_text TEXT NOT NULL, reply TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE memories(id INTEGER PRIMARY KEY, summary TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, source_text TEXT NOT NULL, source_message_id TEXT NOT NULL, created_at TEXT NOT NULL);
                INSERT INTO turns VALUES ('old', 's', '我想去公园', '好', '2026-11-24T12:00:00+00:00');
                INSERT INTO memories VALUES (1, '想去公园', 'wish', '未知', '我想去公园', 'old', '2026-11-24T12:00:00+00:00');
                INSERT INTO memories VALUES (2, '喜欢安静', 'preference', '未知', '我想去公园', 'old', '2026-11-24T12:00:00+00:00');""")
        legacy = CompanionService(path, self.model)
        migrated = next(row for row in legacy.list_memories() if row["id"] == 2)
        self.assertEqual((migrated["layer"], migrated["basis"]), ("profile", "legacy_unverified"))
        legacy.change_memory(1, 1)
        with legacy.connect() as db:
            self.assertEqual(db.execute("SELECT user_text FROM turns WHERE message_id='old'").fetchone()[0], "[关联内容已删除]")

    def test_full_purge_clears_all_tables(self):
        self.post({"session_id": "s", "message_id": "purge-1", "text": "我想去公园"})
        url = self.url.replace("/api/chat", "/api/data")
        req = urllib.request.Request(url, headers={"Authorization": "Bearer test-token"}, method="DELETE")
        with urllib.request.urlopen(req) as response:
            self.assertTrue(json.load(response)["deleted"])
        with self.service.connect() as db:
            for table in ("memories", "turns", "memory_versions", "memory_origins", "turn_memory_refs", "redacted_turns", "profile_candidates", "candidate_sources", "pending_confirmations"):
                self.assertEqual(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0)

    def test_layers_migration_and_evidence(self):
        class ProfileModel(ScriptedModel):
            def complete(self, messages, json_output=False):
                if json_output and "值得未来陪伴" in messages[0]["content"]:
                    text = json.loads(messages[-1]["content"])["用户原话"]
                    return json.dumps({"memories": [
                        {"summary": "喜欢安静", "kind": "preference", "status": "未知", "evidence": text},
                        {"summary": "性格外向", "kind": "personality", "status": "未知", "evidence": "用户没说过"},
                    ], "updates": []}, ensure_ascii=False)
                return super().complete(messages, json_output)

        model = ProfileModel()
        service = CompanionService(self.path, model)
        service.chat("s", "layer-1", "我喜欢安静")
        records = service.list_memories()
        good = next(row for row in records if row["summary"] == "喜欢安静")
        self.assertEqual(good["layer"], "profile")
        self.assertEqual(good["evidence"], "我喜欢安静")
        self.assertFalse(any(row["summary"] == "性格外向" for row in records))
        service.chat("s", "layer-2", "今天想做什么")
        selection = next(json.loads(call[0][-1]["content"]) for call in model.calls
                         if call[1] and "记忆检索器" in call[0][0]["content"])
        self.assertEqual(selection["长期了解"][0]["id"], good["id"])
        self.assertIn("我喜欢安静", selection["本次对话"][0]["user_text"])

    def test_long_term_is_not_displaced_by_recent_events(self):
        self.service.clock = lambda: datetime(2026, 11, 27, 12, tzinfo=timezone.utc)
        with self.service.connect() as db:
            db.execute("INSERT INTO turns VALUES ('seed-profile','seed','我喜欢安静','','2026-01-01T00:00:00+00:00')")
            db.execute("INSERT INTO memories (id,summary,kind,status,source_text,source_message_id,created_at,layer,basis) VALUES (1,'喜欢安静','preference','未知','我喜欢安静','seed-profile','2026-01-01T00:00:00+00:00','profile','legacy_unverified')")
            for index in range(2, 105):
                message_id = f"seed-{index}"
                db.execute("INSERT INTO turns VALUES (?, 'seed', '普通经历', '', '2026-11-24T00:00:00+00:00')", (message_id,))
                db.execute("INSERT INTO memories (id,summary,kind,status,source_text,source_message_id,created_at) VALUES (?, '普通经历', 'experience', '未知', '普通经历', ?, '2026-11-24T00:00:00+00:00')", (index, message_id))
        self.service.chat("s", "many", "有空做什么")
        selection = next(json.loads(call[0][-1]["content"]) for call in self.model.calls
                         if call[1] and "记忆检索器" in call[0][0]["content"])
        self.assertEqual(selection["长期了解"][0]["id"], 1)
        self.assertEqual(len(selection["近期近况"]), 100)

    def test_candidate_confirmation_and_source_deletion(self):
        class ObservationModel(ScriptedModel):
            def complete(self, messages, json_output=False):
                if json_output and "记忆检索器" in messages[0]["content"]:
                    data = json.loads(messages[-1]["content"])
                    items = data["长期了解"] + data["近期近况"] + data["较早经历"]
                    options = data["待确认观察"]
                    return json.dumps({"ids": [item["id"] for item in items[:6]],
                                       "ask_candidate_id": options[0]["id"] if options and "散步" in data["当前话语"] else None})
                if json_output and "值得未来陪伴" in messages[0]["content"]:
                    data = json.loads(messages[-1]["content"])
                    text = data["用户原话"]
                    memories = [{"summary": text, "kind": "experience", "status": "已发生", "evidence": text}] if "散步" in text else []
                    prior = data["既有经历原话"]
                    observations = [{"subject": "user", "kind": "habit", "summary": "晚饭后喜欢散步", "from_memory_id": prior[0]["id"],
                                     "prior_quote": prior[0]["source_text"], "current_quote": text}] if prior and memories else []
                    return json.dumps({"memories": memories, "updates": [], "observations": observations}, ensure_ascii=False)
                return super().complete(messages, json_output)

        clock = [datetime(2026, 11, 20, 12, tzinfo=timezone.utc)]
        service = CompanionService(self.path, ObservationModel(), clock=lambda: clock[0])
        service.chat("one", "walk-1", "我今天晚饭后散步了")
        self.assertEqual(service.list_profile_candidates(), [])
        clock[0] += timedelta(days=1)
        service.chat("two", "walk-2", "我又在晚饭后散步了")
        candidate = service.list_profile_candidates()[0]
        self.assertEqual(candidate["state"], "ready")
        self.assertEqual(len(candidate["sources"]), 2)
        quiet = service.chat("quiet", "walk-quiet", "散步的事，我不想说话")
        self.assertNotIn("平时也经常这样吗", quiet["reply"])
        self.assertEqual(service.list_profile_candidates()[0]["state"], "ready")
        clock[0] += timedelta(days=1)
        question = service.chat("three", "walk-3", "说说散步的事")
        self.assertIn("平时也经常这样吗", question["reply"])
        self.assertEqual(service.list_profile_candidates()[0]["state"], "asked")
        clock[0] += timedelta(minutes=1)
        answer = service.chat("three", "walk-confirm", "是的")
        self.assertIn("记住", answer["reply"])
        self.assertEqual(service.chat("three", "walk-confirm", "是的"), answer)
        confirmed = next(row for row in service.list_memories() if row["basis"] == "user_confirmed")
        self.assertEqual(confirmed["kind"], "habit")
        self.assertEqual(service.list_profile_candidates()[0]["state"], "confirmed")
        source_id = candidate["sources"][0]["memory_id"]
        source = next(row for row in service.list_memories() if row["id"] == source_id)
        self.assertEqual(service.deletion_preview(source_id)["dependent_candidates"][0]["id"], candidate["id"])
        service.change_memory(source_id, source["version"])
        self.assertFalse(any(row["id"] == confirmed["id"] for row in service.list_memories()))
        self.assertEqual(service.list_profile_candidates(), [])

    def test_confirmation_answer_exactness(self):
        from server import confirmation_answer, has_explicit_profile_scope
        self.assertEqual(confirmation_answer("是的。"), "confirmed")
        self.assertEqual(confirmation_answer("不是"), "rejected")
        self.assertIsNone(confirmation_answer("是的，但是最近不是这样"))
        self.assertIsNone(confirmation_answer("先不聊这个"))
        self.assertIsNone(confirmation_answer("嗯"))
        self.assertFalse(has_explicit_profile_scope("刚和陌生人相处了一会，我想聊聊自己的表现"))
        self.assertFalse(has_explicit_profile_scope("我今天喜欢安静"))
        self.assertTrue(has_explicit_profile_scope("我通常每天晚饭后都散步"))
        self.assertTrue(has_explicit_profile_scope("我觉得自己和陌生人相处时有点慢热"))

    def test_expired_and_rejected_confirmations(self):
        clock = [datetime(2026, 11, 20, 12, tzinfo=timezone.utc)]
        service = CompanionService(self.path, self.model, clock=lambda: clock[0])
        with service.connect() as db:
            db.execute("INSERT INTO profile_candidates (kind,summary,state,created_at,creation_message_id,last_asked_at) VALUES ('habit','晚饭后散步','asked',?,?,?)", (clock[0].isoformat(), "old", clock[0].isoformat()))
            candidate = db.execute("SELECT id FROM profile_candidates").fetchone()[0]
            db.execute("INSERT INTO pending_confirmations VALUES ('session',?,'question',?)", (candidate, clock[0].isoformat()))
        clock[0] += timedelta(minutes=11)
        service.chat("session", "late", "是的")
        self.assertEqual(service.list_profile_candidates()[0]["state"], "deferred")
        self.assertFalse(any(row["basis"] == "user_confirmed" for row in service.list_memories()))
        with service.connect() as db:
            db.execute("UPDATE profile_candidates SET state='asked',last_asked_at=? WHERE id=?", (clock[0].isoformat(), candidate))
            db.execute("INSERT INTO pending_confirmations VALUES ('session',?,'question2',?)", (candidate, clock[0].isoformat()))
        reply = service.chat("session", "reject", "不是")
        self.assertIn("不会", reply["reply"])
        self.assertEqual(service.list_profile_candidates()[0]["state"], "rejected")
        self.assertFalse(any(row["basis"] == "user_confirmed" for row in service.list_memories()))

    def test_candidate_list_api(self):
        with self.service.connect() as db:
            db.execute("INSERT INTO profile_candidates (kind,summary,state,created_at,creation_message_id) VALUES ('habit','晚饭后可能散步','ready','2026-11-24T12:00:00+00:00','turn')")
        url = self.url.replace("/api/chat", "/api/profile-candidates")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": "Bearer test-token"})) as response:
            self.assertEqual(json.load(response)["candidates"][0]["summary"], "晚饭后可能散步")


if __name__ == "__main__":
    unittest.main()
