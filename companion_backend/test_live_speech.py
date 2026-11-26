"""Exercise Qwen TTS and then ASR on its synthetic speech, without saving audio."""
import os
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from speech import QwenSpeech
from server import make_handler

key = os.environ.get("COMPANION_MODEL_API_KEY")
if not key:
    raise SystemExit("请先设置 COMPANION_MODEL_API_KEY")
base = os.environ.get("COMPANION_MODEL_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
speech = QwenSpeech(base, key)
server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(None, "test-token", speech))
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
base = f"http://127.0.0.1:{server.server_port}"
try:
    req = urllib.request.Request(base + "/api/tts", json.dumps({"text": "你好，我们今天去公园散步吧。"}, ensure_ascii=False).encode("utf-8"),
        {"Authorization": "Bearer test-token", "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=140) as response:
        pcm = response.read()
    print("语音合成成功，PCM 字节数：", len(pcm), flush=True)
    req = urllib.request.Request(base + "/api/asr", pcm, {"Authorization": "Bearer test-token", "Content-Type": "audio/pcm"}, method="POST")
    with urllib.request.urlopen(req, timeout=70) as response:
        print("语音识别结果：", json.load(response)["text"], flush=True)
finally:
    server.shutdown()
    server.server_close()
    thread.join()
