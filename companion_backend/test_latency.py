"""Measure synthetic real-model turn latency without changing the user's database."""
import os
import tempfile
import time
from pathlib import Path
from server import CompanionService, OpenAICompatibleModel
from speech import QwenSpeech


class TimedModel(OpenAICompatibleModel):
    def complete(self, messages, json_output=False):
        text = messages[0]["content"]
        stage = next((name for needle, name in (("记忆检索器", "记忆选择"), ("事实核对器", "回复核对"),
                      ("核对复审员", "核对复审"), ("修正陪伴机器人", "回复修正"),
                      ("值得未来陪伴", "记忆提取"), ("观察候选提取器", "候选观察")) if needle in text), "回复生成")
        start = time.perf_counter()
        try:
            return super().complete(messages, json_output)
        finally:
            print(f"{stage}: {time.perf_counter()-start:.2f} 秒", flush=True)


def main():
    key = os.environ.get("COMPANION_MODEL_API_KEY")
    if not key:
        raise SystemExit("请先设置 COMPANION_MODEL_API_KEY")
    base = os.environ.get("COMPANION_MODEL_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    model = TimedModel(base, key, os.environ.get("COMPANION_MODEL_NAME", "qwen3.8-flash"))
    speech = QwenSpeech(base, key)
    start = time.perf_counter()
    pcm = speech.synthesize("你好。")
    print(f"语音合成与下载: {time.perf_counter()-start:.2f} 秒", flush=True)
    start = time.perf_counter()
    recognized = speech.recognize(pcm)
    print(f"语音识别: {time.perf_counter()-start:.2f} 秒；识别结果: {recognized}", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        service = CompanionService(Path(directory) / "latency.db", model)
        start = time.perf_counter()
        result = service.chat("latency", "synthetic-greeting", "你好")
        print(f"后端完整对话: {time.perf_counter()-start:.2f} 秒；回复: {result['reply']}", flush=True)


if __name__ == "__main__":
    main()
