"""Experimental local speaker embeddings. Scores are not authentication."""
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / '.speaker_assets' / 'wespeaker_zh_cnceleb_resnet34.onnx'
MODEL_SHA256 = 'f86cd6c509f331f0e20b07bd48d1b2eb7de54202643401c4e84695ac861a0e5a'
PROFILE = ROOT / 'voiceprints' / 'owner.json'
SAMPLES = ROOT / 'voice_samples'


class VoiceprintError(Exception):
    def __init__(self, message, code='invalid_input'):
        super().__init__(message)
        self.code = code


def sample_paths(directory=SAMPLES):
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if not p.is_symlink() and p.is_file()
                  and re.fullmatch(r'enrollment-[0-9a-f]{32}-\d{2}\.wav', p.name))


def read_pcm(path):
    try:
        with wave.open(str(path), 'rb') as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, 'NONE'):
                raise VoiceprintError('只支持 16kHz、16 位单声道 PCM WAV')
            count = wav.getnframes()
            if not 12800 <= count <= 16000 * 8:
                raise VoiceprintError('音频长度必须为 0.8 至 8 秒')
            pcm = wav.readframes(count)
            if len(pcm) != count * 2:
                raise VoiceprintError('WAV 数据不完整')
            return pcm
    except (OSError, EOFError, wave.Error) as exc:
        raise VoiceprintError('无法读取 WAV') from exc


def cosine(a, b):
    if len(a) != len(b) or not a:
        raise VoiceprintError('声纹维度不匹配')
    na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(x*x for x in b))
    if not math.isfinite(na) or not math.isfinite(nb) or na < 1e-12 or nb < 1e-12:
        raise VoiceprintError('声纹向量无效')
    return sum(x*y for x, y in zip(a, b)) / (na * nb)


def average_embedding(vectors):
    if not vectors or any(len(v) != len(vectors[0]) for v in vectors):
        raise VoiceprintError('声纹维度不匹配')
    normalized = []
    for v in vectors:
        norm = math.sqrt(sum(x*x for x in v))
        if not math.isfinite(norm) or norm < 1e-12:
            raise VoiceprintError('声纹向量无效')
        normalized.append([x/norm for x in v])
    result = [sum(values)/len(normalized) for values in zip(*normalized)]
    norm = math.sqrt(sum(x*x for x in result))
    if not math.isfinite(norm) or norm < 1e-12:
        raise VoiceprintError('声纹均值无效')
    return [x/norm for x in result]


class VoiceprintEngine:
    def __init__(self, model=MODEL):
        model = Path(model)
        if not model.is_file() or hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
            raise VoiceprintError('声纹模型不存在或校验失败，请检查模型文件')
        sys.path.insert(0, str(ROOT / '.speaker_deps'))
        try:
            import numpy as np
            import sherpa_onnx
        except ImportError as exc:
            raise VoiceprintError('缺少声纹依赖，请按文档安装') from exc
        self.np = np
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=2, provider='cpu')
        if not config.validate():
            raise VoiceprintError('模型配置无效')
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self.lock = threading.Lock()

    def embed(self, pcm):
        if not isinstance(pcm, bytes) or len(pcm) % 2:
            raise VoiceprintError('PCM 格式无效', 'invalid_pcm')
        if len(pcm) < 25600:
            raise VoiceprintError('音频不足 0.8 秒', 'audio_too_short')
        if len(pcm) > 256000:
            raise VoiceprintError('音频超过 8 秒', 'audio_too_long')
        np = self.np
        audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(audio * audio)))
        peak = float(np.max(np.abs(audio)))
        if not np.isfinite(rms) or rms < 0.0003 or peak == 0:
            raise VoiceprintError('声音能量不足，不能提取声纹', 'low_energy')
        # Limited gain helps quiet PCM reach the existing model; it does not
        # increase signal-to-noise ratio or establish that speech is present.
        gain = min(10.0, 0.01 / rms, 0.9 / peak) if rms < 0.003 else 1.0
        if gain > 1.0:
            audio *= gain
        frames = audio[:len(audio)//480*480].reshape(-1, 480)
        energy = np.sqrt(np.mean(frames * frames, axis=1))
        # Crude energy check, not voice activity detection or speaker isolation.
        active = float(np.count_nonzero(energy >= 0.003) * 0.03)
        if active < 0.3:
            raise VoiceprintError('声音能量不足，不能提取声纹', 'low_energy')
        with self.lock:
            stream = self.extractor.create_stream()
            stream.accept_waveform(sample_rate=16000, waveform=audio)
            stream.input_finished()
            if not self.extractor.is_ready(stream):
                raise VoiceprintError('模型未就绪，可能是音频过短', 'model_not_ready')
            vector = [float(x) for x in self.extractor.compute(stream)]
        if len(vector) != self.extractor.dim or not all(math.isfinite(x) for x in vector):
            raise VoiceprintError('模型返回无效声纹', 'invalid_embedding')
        return vector, {'duration_seconds': round(len(audio)/16000, 2),
                        'above_energy_seconds': round(active, 2), 'may_be_truncated': len(audio) >= 128000,
                        'gain_applied': round(gain, 2),
                        'low_confidence': len(audio) < 32000 or active < 1.0 or gain > 1.0,
                        'energy_check_is_not_vad': True}


def save_profile(vectors, path=PROFILE):
    if len(vectors) < 3:
        raise VoiceprintError('至少需要 3 段本人语音')
    if path.exists():
        raise VoiceprintError('已有声纹模板，请先显式删除再注册')
    payload = {'version': 1, 'model_sha256': MODEL_SHA256, 'enrollment_count': len(vectors),
               'embedding': average_embedding(vectors)}
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of an existing profile.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as out:
            json.dump(payload, out, ensure_ascii=False, allow_nan=False)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def load_profile(path=PROFILE):
    try:
        if path.is_symlink():
            raise VoiceprintError('不接受模板符号链接')
        with path.open(encoding='utf8') as f:
            data = json.load(f)
        vector = data['embedding']
        if (data.get('version') != 1 or data.get('model_sha256') != MODEL_SHA256
                or not isinstance(vector, list) or len(vector) != 256
                or not all(type(x) in (float, int) and math.isfinite(x) for x in vector)):
            raise VoiceprintError('声纹模板格式或模型不匹配')
        cosine(vector, vector)
        return vector
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise VoiceprintError('无法读取有效声纹模板') from exc


class VoiceprintShadow:
    """Temporarily score ASR audio in a bounded worker; never makes identity decisions."""
    def __init__(self, engine, profile=None, clock=time.monotonic, profile_loader=None):
        self.engine, self.clock = engine, clock
        self.profile_loader = profile_loader or (lambda: profile)
        self.profile = None
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='voiceprint')
        self.generation = 0
        self.remaining = 0
        self.expires = 0
        self.busy = False
        self.results = []

    def arm(self, count=3, seconds=600):
        if type(count) is not int or not 1 <= count <= 10 or type(seconds) is not int or not 30 <= seconds <= 600:
            raise ValueError('invalid count or duration')
        profile = self.profile_loader()
        cosine(profile, profile)
        with self.lock:
            self.generation += 1
            self.remaining = count
            self.expires = self.clock() + seconds
            self.results = []
            self.profile = profile
            return self._status()

    def stop(self):
        with self.lock:
            self.generation += 1
            self.remaining = 0
            self.results = []
            self.profile = None
            return self._status()

    def _status(self):
        if self.remaining and self.clock() >= self.expires:
            self.remaining = 0
            self.profile = None
        return {'armed': self.remaining > 0, 'remaining': self.remaining, 'busy': self.busy,
                'results': list(self.results), 'identity_verification_enabled': False}

    def status(self):
        with self.lock:
            return self._status()

    def submit(self, pcm):
        with self.lock:
            self._status()
            if not self.remaining or self.busy:
                return False
            self.busy = True
            self.remaining -= 1
            generation = self.generation
            profile = self.profile
            if not self.remaining:
                self.profile = None
        try:
            self.executor.submit(self._process, pcm, generation, profile)
        except RuntimeError:
            with self.lock:
                self.busy = False
            return False
        return True

    def _process(self, pcm, generation, profile):
        started = time.perf_counter()
        try:
            vector, quality = self.engine.embed(pcm)
            result = {'cosine_similarity': round(cosine(vector, profile), 4), 'signal': quality,
                      'processing_ms': round((time.perf_counter() - started) * 1000)}
        except VoiceprintError as exc:
            result = {'error': exc.code, 'duration_seconds': round(len(pcm)/32000, 2) if isinstance(pcm, bytes) else None}
        except Exception:
            result = {'error': 'voiceprint_processing_failed'}
        with self.lock:
            self.busy = False
            # Stop, re-arm, or expiry invalidates any result still in flight.
            if generation == self.generation and self.clock() < self.expires:
                self.results.append(result)
