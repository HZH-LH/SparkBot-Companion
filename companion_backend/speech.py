"""Qwen non-realtime speech adapter; PCM is 16 kHz, 16-bit, mono."""
import base64
import hashlib
import io
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
import wave
from collections import OrderedDict
from urllib.parse import urlsplit, urlunsplit


class SpeechError(Exception):
    def __init__(self, message, code='provider_error', http_status=None):
        super().__init__(message)
        self.code = code
        self.http_status = http_status


class QwenSpeech:
    def __init__(self, base_url, api_key):
        self.base = base_url.rstrip("/")
        self.api_key = api_key
        self.origin = self.base.removesuffix("/compatible-mode/v1")
        self.tts_cache = OrderedDict()
        self.tts_cache_lock = threading.Lock()
        self.tts_cache_enabled = os.environ.get('COMPANION_TTS_CACHE') == '1'
        self.asr_pool = None
        if os.environ.get('COMPANION_ASR_KEEPALIVE') == '1':
            try:
                import urllib3
                host = urlsplit(self.base).hostname or ''
                proxy = urllib.request.getproxies().get('https')
                pool_class = urllib3.ProxyManager if proxy and not urllib.request.proxy_bypass(host) else urllib3.PoolManager
                kwargs = {'num_pools': 2, 'maxsize': 4, 'retries': False,
                          'timeout': urllib3.Timeout(connect=10, read=60)}
                self.asr_pool = pool_class(proxy, **kwargs) if pool_class is urllib3.ProxyManager else pool_class(**kwargs)
            except (ImportError, ValueError, OSError):
                self.asr_pool = None

    def _post(self, url, payload):
        request = urllib.request.Request(url, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            {"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise SpeechError('语音服务调用失败', 'provider_http', exc.code) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise SpeechError('语音服务调用超时', 'provider_timeout') from exc
        except urllib.error.URLError as exc:
            code = 'provider_timeout' if isinstance(exc.reason, (TimeoutError, socket.timeout)) else 'provider_connection'
            raise SpeechError('语音服务调用失败', code) from exc
        except (OSError, ValueError) as exc:
            raise SpeechError("语音服务调用失败", 'provider_response') from exc

    def recognize(self, pcm):
        if not pcm or len(pcm) > 640000 or len(pcm) % 2:
            raise ValueError("invalid PCM")
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        uri = "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        request_data = {"model": os.environ.get("COMPANION_ASR_MODEL", "qwen3-asr-flash"),
            "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": uri}}]}],
            "stream": False}
        result = self._post_asr(self.base + "/chat/completions", request_data)
        try:
            text = result["choices"][0]["message"]["content"]
            if not isinstance(text, str):
                raise ValueError()
            return text.strip()
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise SpeechError("语音识别响应无效", 'provider_response') from exc

    def _post_asr(self, url, payload):
        if self.asr_pool is None:
            return self._post(url, payload)
        import urllib3
        try:
            response = self.asr_pool.request('POST', url, body=json.dumps(payload, ensure_ascii=False).encode('utf8'),
                headers={'Authorization': 'Bearer ' + self.api_key, 'Content-Type': 'application/json'}, retries=False)
            if response.status != 200:
                raise SpeechError('语音服务调用失败', 'provider_http', response.status)
            return json.loads(response.data)
        except urllib3.exceptions.TimeoutError as exc:
            raise SpeechError('语音服务调用超时', 'provider_timeout') from exc
        except urllib3.exceptions.HTTPError as exc:
            raise SpeechError('语音服务连接失败', 'provider_connection') from exc
        except (ValueError, TypeError) as exc:
            raise SpeechError('语音识别响应无效', 'provider_response') from exc

    def synthesize(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 1000:
            raise ValueError("invalid text")
        # Optional, process-local and bounded: exact matching only, never persisted.
        if not self.tts_cache_enabled or len(text) > 80:
            return self._synthesize_uncached(text)
        identity = json.dumps([text, os.environ.get('COMPANION_TTS_MODEL', 'qwen-audio-3.0-tts-flash'),
                               os.environ.get('COMPANION_TTS_VOICE', 'longanhuan_v3.6'), self.origin], ensure_ascii=False)
        key = hashlib.sha256(identity.encode('utf8')).digest()
        now = time.monotonic()
        with self.tts_cache_lock:
            for old_key, (created, _) in list(self.tts_cache.items()):
                if now - created >= 120:
                    del self.tts_cache[old_key]
            cached = self.tts_cache.get(key)
            if cached is not None:
                self.tts_cache.move_to_end(key)
                if os.environ.get('COMPANION_TIMING') == '1':
                    print('TIMING tts_cache_hit=1', flush=True)
                return cached[1]
        pcm = self._synthesize_uncached(text)
        # Bound both entries and size; never retain exceptionally long output.
        if len(pcm) <= 320000:
            with self.tts_cache_lock:
                self.tts_cache[key] = (time.monotonic(), pcm)
                self.tts_cache.move_to_end(key)
                while len(self.tts_cache) > 8:
                    self.tts_cache.popitem(last=False)
        return pcm

    def _synthesize_uncached(self, text):
        started = time.perf_counter()
        try:
            result = self._post(self.origin + "/api/v1/services/audio/tts/SpeechSynthesizer", {
                "model": os.environ.get("COMPANION_TTS_MODEL", "qwen-audio-3.0-tts-flash"),
                "input": {"text": text, "voice": os.environ.get("COMPANION_TTS_VOICE", "longanhuan_v3.6"), "format": "wav", "sample_rate": 16000}})
        finally:
            if os.environ.get('COMPANION_TIMING') == '1':
                print(f'TIMING tts_provider_ms={int((time.perf_counter()-started)*1000)}', flush=True)
        try:
            url = result["output"]["audio"]["url"]
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname or not parsed.hostname.endswith(".aliyuncs.com"):
                raise ValueError("invalid audio URL")
            # Bailian may return an HTTP OSS link; fetch it over HTTPS instead.
            url = urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, parsed.fragment))
            started = time.perf_counter()
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    data = response.read(4000001)
            finally:
                if os.environ.get('COMPANION_TIMING') == '1':
                    print(f'TIMING tts_download_ms={int((time.perf_counter()-started)*1000)}', flush=True)
            if len(data) > 4000000:
                raise ValueError("audio too large")
            with wave.open(io.BytesIO(data), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, "NONE"):
                    raise ValueError("unexpected audio format")
                return wav.readframes(wav.getnframes())
        except (OSError, KeyError, TypeError, ValueError, wave.Error) as exc:
            raise SpeechError("语音合成响应无效") from exc
