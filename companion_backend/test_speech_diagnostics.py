import contextlib
import io
import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from server import ExclusiveHTTPServer, make_handler
from speech import QwenSpeech, SpeechError


class DiagnosticsTests(unittest.TestCase):
    def test_server_prevents_duplicate_listener(self):
        first = ExclusiveHTTPServer(('127.0.0.1', 0), make_handler(None, 'token'))
        try:
            with self.assertRaises(OSError):
                duplicate = ExclusiveHTTPServer(first.server_address, make_handler(None, 'token'))
                duplicate.server_close()
        finally:
            first.server_close()

    def test_pooled_asr_success_and_http_failure(self):
        class Response:
            def __init__(self, status, body): self.status, self.data = status, body
        class Pool:
            def __init__(self): self.calls = 0
            def request(self, method, url, **kwargs):
                self.calls += 1
                self.last_kwargs = kwargs
                if self.calls == 1:
                    return Response(200, json.dumps({'choices':[{'message':{'content':'你好'}}]}, ensure_ascii=False).encode())
                return Response(429, b'private upstream body')
        client = QwenSpeech('https://example.test/compatible-mode/v1', 'test')
        client.asr_pool = Pool()
        self.assertEqual(client.recognize(b'\0\0'*16000), '你好')
        self.assertFalse(client.asr_pool.last_kwargs['retries'])
        with self.assertRaises(SpeechError) as error:
            client.recognize(b'\0\0'*16000)
        self.assertEqual(error.exception.code, 'provider_http')
        self.assertEqual(error.exception.http_status, 429)
        self.assertNotIn('private upstream body', str(error.exception))

    def test_asr_outcomes_are_correlated_without_logging_content(self):
        class FakeSpeech:
            def __init__(self): self.responses = iter(['识别的私密内容', '', SpeechError('private', 'provider_timeout')])
            def recognize(self, pcm):
                value = next(self.responses)
                if isinstance(value, Exception): raise value
                return value
        output = io.StringIO()
        handler = make_handler(None, 'private-token', FakeSpeech())
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
        try:
            with patch.dict(os.environ, {'COMPANION_TIMING': '1'}), contextlib.redirect_stdout(output):
                for expected in (200, 200, 502):
                    request = urllib.request.Request(f'http://127.0.0.1:{server.server_port}/api/asr',
                        data=b'\x00\x00'*100, method='POST', headers={'Authorization':'Bearer private-token',
                            'X-Companion-Turn-ID':'0123456789abcdef'})
                    try:
                        with urllib.request.urlopen(request, timeout=3) as response: self.assertEqual(response.status, expected)
                    except urllib.error.HTTPError as exc:
                        self.assertEqual(exc.code, expected)
            traces = [json.loads(line[6:]) for line in output.getvalue().splitlines() if line.startswith('TRACE ')]
            self.assertEqual([x['outcome'] for x in traces], ['ok', 'empty', 'error'])
            self.assertTrue(all(x['turn'] == '0123456789abcdef' for x in traces))
            self.assertEqual(traces[-1]['code'], 'provider_timeout')
            self.assertNotIn('private-token', output.getvalue())
            self.assertNotIn('识别的私密内容', output.getvalue())
        finally:
            server.shutdown(); server.server_close(); worker.join()


if __name__ == '__main__': unittest.main()
