import http.client
import json
import threading
import tempfile
from unittest.mock import patch
import unittest
from http.server import ThreadingHTTPServer
from server import make_handler
from voice_samples import VoiceSampleCollector
from realtime_asr import RealtimeASR


class FakeRealtime:
    def __init__(self): self.chunks=[]; self.closed=False
    def append(self, chunk): self.chunks.append(chunk)
    def finish(self): return '第一句，停顿后第二句。'
    def close(self): self.closed=True


class RealtimeTests(unittest.TestCase):
    def test_manual_commit_returns_only_final_result(self):
        class Socket:
            def __init__(self):
                self.sent=[]
                self.events=iter([{'type':'session.created'}, {'type':'session.updated'},
                    {'type':'conversation.item.input_audio_transcription.text','text':'partial'},
                    {'type':'conversation.item.input_audio_transcription.completed','transcript':'最终文本'},
                    {'type':'session.finished'}])
            def send(self, data):self.sent.append(json.loads(data))
            def recv(self):return json.dumps(next(self.events),ensure_ascii=False)
            def close(self):pass
        sock=Socket()
        with patch('websocket.create_connection',return_value=sock):
            client=RealtimeASR('https://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1','secret')
            client.append(b'\0\0'*200)
            self.assertEqual(client.finish(),'最终文本')
            client.close()
        self.assertIsNone(sock.sent[0]['session']['turn_detection'])
        self.assertEqual([x['type'] for x in sock.sent],['session.update','input_audio_buffer.append','input_audio_buffer.commit','session.finish'])

    def test_upstream_failure_reports_error_and_closes_stream(self):
        class Failing(FakeRealtime):
            def append(self, chunk): raise RuntimeError('simulated failure')
        streams=[]
        def factory():
            obj=Failing();streams.append(obj);return obj
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(None,'token',realtime_factory=factory))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
            conn.request('POST','/api/asr-stream',body=iter([b'\0\0'*100]),
                         headers={'Authorization':'Bearer token'},encode_chunked=True)
            response=conn.getresponse();data=json.loads(response.read());conn.close()
            self.assertEqual(response.status,502)
            self.assertEqual(data['error'],'streaming_unavailable')
            self.assertTrue(streams[0].closed)
        finally:
            server.shutdown();server.server_close();thread.join()

    def test_chunked_protocol_and_final_only(self):
        streams=[]
        def factory():
            stream=FakeRealtime(); streams.append(stream); return stream
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(None,'token',realtime_factory=factory))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
            conn.request('POST','/api/asr-stream',body=iter([b'\x01\x00'*100,b'\0\0'*80,b'\x02\x00'*100]),
                         headers={'Authorization':'Bearer token'},encode_chunked=True)
            response=conn.getresponse(); data=json.loads(response.read());conn.close()
            self.assertEqual(response.status,200)
            self.assertEqual(data['text'],'第一句，停顿后第二句。')
            self.assertEqual([len(x) for x in streams[0].chunks],[200,160,200])
            self.assertTrue(streams[0].closed)
            conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
            conn.request('POST','/api/asr-stream',body=iter([b'\0\0']),encode_chunked=True)
            response=conn.getresponse();response.read();conn.close()
            self.assertEqual(response.status,401)
        finally:
            server.shutdown();server.server_close();thread.join()

    def test_streaming_respects_opt_in_voice_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            collector=VoiceSampleCollector(directory)
            collector.arm(1,30)
            server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(None,'token',voice_collector=collector,realtime_factory=FakeRealtime))
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
                pcm=b'\x01\x00' * 16000
                conn.request('POST','/api/asr-stream',body=iter([pcm[:8000],pcm[8000:16000],pcm[16000:24000],pcm[24000:]]),
                             headers={'Authorization':'Bearer token'},encode_chunked=True)
                response=conn.getresponse();response.read();conn.close()
                self.assertEqual(response.status,200)
                # Existing collector requires >= 2 seconds; the stream must not bypass it.
                self.assertEqual(collector.status()['saved'],0)
                conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
                pcm=b'\x01\x00' * 32000
                conn.request('POST','/api/asr-stream',body=(pcm[i:i+8000] for i in range(0,len(pcm),8000)),
                             headers={'Authorization':'Bearer token'},encode_chunked=True)
                response=conn.getresponse();response.read();conn.close()
                self.assertEqual(response.status,200)
                self.assertEqual(collector.status()['saved'],1)
            finally:
                server.shutdown();server.server_close();thread.join()


if __name__ == '__main__': unittest.main()
