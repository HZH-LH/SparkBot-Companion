import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from voiceprint import VoiceprintEngine, VoiceprintError, VoiceprintShadow, average_embedding, cosine, load_profile, save_profile


class VoiceprintTests(unittest.TestCase):
    def test_vector_math_and_profile_validation(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1)
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0)
        self.assertEqual(average_embedding([[1, 0], [2, 0]]), [1, 0])
        with self.assertRaises(VoiceprintError):
            cosine([0, 0], [1, 0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'owner.json'
            v = [1.0] + [0.0] * 255
            save_profile([v, v, v], path)
            self.assertAlmostEqual(cosine(load_profile(path), v), 1)
            with self.assertRaises(VoiceprintError):
                save_profile([v, v, v], path)
            data = json.loads(path.read_text(encoding='utf8'))
            data['model_sha256'] = 'wrong'
            path.write_text(json.dumps(data), encoding='utf8')
            with self.assertRaises(VoiceprintError):
                load_profile(path)

    def test_shadow_is_explicit_bounded_and_stop_discards_inflight(self):
        class Engine:
            def __init__(self):
                self.started, self.release = threading.Event(), threading.Event()
            def embed(self, pcm):
                self.started.set()
                if not self.release.wait(2):
                    raise RuntimeError('test timeout')
                return [1., 0.], {'duration_seconds': 2}
        engine = Engine(); shadow = VoiceprintShadow(engine, [1., 0.])
        self.assertFalse(shadow.submit(b'audio'))
        shadow.arm(count=2, seconds=30)
        self.assertTrue(shadow.submit(b'audio'))
        self.assertTrue(engine.started.wait(2))
        self.assertFalse(shadow.submit(b'audio'))  # no queue growth
        shadow.stop(); engine.release.set()
        for _ in range(100):
            if not shadow.status()['busy']:
                break
            time.sleep(.01)
        self.assertEqual(shadow.status()['results'], [])
        self.assertFalse(shadow.status()['identity_verification_enabled'])
        shadow.arm(count=1, seconds=30)
        self.assertTrue(shadow.submit(b'audio'))
        for _ in range(100):
            if shadow.status()['results']:
                break
            time.sleep(.01)
        self.assertEqual(shadow.status()['results'][0]['cosine_similarity'], 1.0)
        self.assertFalse(shadow.status()['armed'])
        shadow.executor.shutdown(wait=True)

    def test_removed_template_cannot_arm_again(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'owner.json'
            v = [1.] + [0.] * 255
            save_profile([v, v, v], path)
            shadow = VoiceprintShadow(object(), profile_loader=lambda: load_profile(path))
            shadow.arm(1, 30)
            shadow.stop()
            self.assertIsNone(shadow.profile)
            path.unlink()
            with self.assertRaises(VoiceprintError):
                shadow.arm(1, 30)
            shadow.executor.shutdown(wait=True)

    def test_shadow_reports_sanitized_failure_and_duration(self):
        class Engine:
            def embed(self, pcm):
                raise VoiceprintError('secret text not returned', 'audio_too_short')
        shadow = VoiceprintShadow(Engine(), [1., 0.])
        shadow.arm(1, 30)
        shadow.submit(b'\0\0' * 8000)
        shadow.executor.shutdown(wait=True)
        result = shadow.status()['results'][0]
        self.assertEqual(result, {'error': 'audio_too_short', 'duration_seconds': .5})

    def test_quiet_and_short_inputs_are_uncertain_and_silence_rejected(self):
        import math
        import struct
        import numpy as np
        class Stream:
            def accept_waveform(self, **kwargs): pass
            def input_finished(self): pass
        class Extractor:
            dim = 2
            def create_stream(self): return Stream()
            def is_ready(self, stream): return True
            def compute(self, stream): return [1.0, 0.0]
        engine = VoiceprintEngine.__new__(VoiceprintEngine)
        engine.np, engine.extractor, engine.lock = np, Extractor(), threading.Lock()
        samples = [int(40 * math.sin(2 * math.pi * 220 * i / 16000)) for i in range(12800)]
        pcm = struct.pack('<' + 'h' * len(samples), *samples)
        _, quality = engine.embed(pcm)
        self.assertTrue(quality['low_confidence'])
        self.assertGreater(quality['gain_applied'], 1)
        self.assertTrue(quality['energy_check_is_not_vad'])
        with self.assertRaises(VoiceprintError) as error:
            engine.embed(b'\0\0' * 12800)
        self.assertEqual(error.exception.code, 'low_energy')
        with self.assertRaises(VoiceprintError) as error:
            engine.embed(b'\0\0' * 12799)
        self.assertEqual(error.exception.code, 'audio_too_short')


if __name__ == '__main__':
    unittest.main()
