import os
import unittest
from unittest.mock import patch
from speech import QwenSpeech


class FakeSpeech(QwenSpeech):
    def __init__(self):
        super().__init__('https://example.test/compatible-mode/v1', 'test')
        self.calls = 0
    def _synthesize_uncached(self, text):
        self.calls += 1
        return b'pcm:' + text.encode('utf8')


class SpeechCacheTests(unittest.TestCase):
    def test_opt_in_exact_match_and_voice_change(self):
        with patch.dict(os.environ, {'COMPANION_TTS_CACHE': '1'}, clear=False):
            speech = FakeSpeech()
            first = speech.synthesize('你好')
            self.assertEqual(speech.synthesize('你好'), first)
            self.assertEqual(speech.calls, 1)
            speech.synthesize('你好呀')
            with patch.dict(os.environ, {'COMPANION_TTS_VOICE': 'different'}, clear=False):
                speech.synthesize('你好')
            self.assertEqual(speech.calls, 3)

    def test_default_off_expiration_and_size_bound(self):
        with patch.dict(os.environ, {'COMPANION_TTS_CACHE': '0'}, clear=False):
            speech = FakeSpeech(); speech.synthesize('你好'); speech.synthesize('你好')
            self.assertEqual(speech.calls, 2)
        with patch.dict(os.environ, {'COMPANION_TTS_CACHE': '1'}, clear=False):
            speech = FakeSpeech()
            with patch('speech.time.monotonic', side_effect=[0, 0, 121, 121]):
                speech.synthesize('你好'); speech.synthesize('你好')
            self.assertEqual(speech.calls, 2)
            for i in range(10): speech.synthesize(f'第{i}条')
            self.assertLessEqual(len(speech.tts_cache), 8)


if __name__ == '__main__':
    unittest.main()
