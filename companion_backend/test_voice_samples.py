import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path

from server import make_handler
from voice_samples import VoiceSampleCollector
from voiceprint import VoiceprintShadow


class DummySpeech:
    def recognize(self, pcm):
        return "合成测试"


class VoiceSampleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.directory=Path(self.temp.name)/"samples"
        self.now=[100.0]
        self.collector=VoiceSampleCollector(self.directory,clock=lambda:self.now[0])
        self.pcm=b"\x01\x02"*(16000*3)

    def tearDown(self):
        self.temp.cleanup()

    def test_explicit_arm_bounded_samples_and_wav_format(self):
        self.assertFalse(self.collector.capture_if_armed(self.pcm))
        self.assertFalse(self.directory.exists())
        self.collector.arm(2,30)
        self.assertFalse(self.collector.capture_if_armed(b"\0\0"*100))
        self.assertEqual(self.collector.status()["remaining"],2)
        self.assertTrue(self.collector.capture_if_armed(self.pcm))
        self.assertTrue(self.collector.capture_if_armed(self.pcm))
        self.assertFalse(self.collector.capture_if_armed(self.pcm))
        self.assertEqual(self.collector.status()["saved"],2)
        files=list(self.directory.glob("*.wav")); self.assertEqual(len(files),2)
        with wave.open(str(files[0]),"rb") as stream:
            self.assertEqual((stream.getnchannels(),stream.getsampwidth(),stream.getframerate()),(1,2,16000))
            self.assertEqual(stream.readframes(stream.getnframes()),self.pcm)
        inspected=self.collector.inspect_local()
        self.assertEqual(len(inspected),2)
        self.assertEqual(inspected[0]["duration_seconds"],3.0)
        self.assertEqual(inspected[0]["clipped_percent"],0.0)

    def test_expiry_stop_restart_and_scoped_deletion(self):
        self.collector.arm(2,30); self.assertTrue(self.collector.capture_if_armed(self.pcm))
        self.now[0]+=31
        self.assertFalse(self.collector.capture_if_armed(self.pcm))
        restarted=VoiceSampleCollector(self.directory,clock=lambda:self.now[0])
        self.assertFalse(restarted.capture_if_armed(self.pcm))
        self.collector.arm(2,30); self.collector.stop()
        self.assertFalse(self.collector.capture_if_armed(self.pcm))
        keep=self.directory/"other.wav"; keep.write_bytes(b"keep")
        self.assertEqual(self.collector.delete_all()["deleted"],1)
        self.assertTrue(keep.exists())

    def test_control_requires_token_and_loopback(self):
        handler=make_handler(None,"test-token",DummySpeech(),self.collector)
        fake=object.__new__(handler); fake.headers={"Authorization":"Bearer test-token"}; fake.client_address=("192.0.2.1",1234)
        result=[]; fake.respond=lambda status, payload:result.append((status,payload))
        self.assertFalse(fake.voice_control_allowed()); self.assertEqual(result[0][0],403)
        server=ThreadingHTTPServer(("127.0.0.1",0),handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        root=f"http://127.0.0.1:{server.server_port}"
        try:
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(root+"/api/voice-capture",timeout=3)
            self.assertEqual(error.exception.code,401)
            headers={"Authorization":"Bearer test-token","Content-Type":"application/json"}
            request=urllib.request.Request(root+"/api/voice-capture/arm",json.dumps({"count":1,"seconds":30}).encode(),headers,method="POST")
            with urllib.request.urlopen(request,timeout=3) as response: self.assertTrue(json.load(response)["armed"])
            request=urllib.request.Request(root+"/api/asr",self.pcm,headers,method="POST")
            with urllib.request.urlopen(request,timeout=3) as response: self.assertEqual(json.load(response)["text"],"合成测试")
            request=urllib.request.Request(root+"/api/voice-capture",headers=headers)
            with urllib.request.urlopen(request,timeout=3) as response: self.assertEqual(json.load(response)["saved"],1)
            self.assertEqual(len(list(self.directory.glob("*.wav"))),1)
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_voiceprint_control_and_asr_shadow_do_not_change_response(self):
        class Engine:
            def embed(self, pcm):
                return [1., 0.], {'duration_seconds': 3}
        shadow = VoiceprintShadow(Engine(), [1., 0.])
        handler = make_handler(None, 'test-token', DummySpeech(), self.collector, shadow)
        fake=object.__new__(handler); fake.headers={'Authorization':'Bearer test-token'}; fake.client_address=('192.0.2.1',1234)
        result=[]; fake.respond=lambda status, payload:result.append((status,payload))
        fake.path='/api/voiceprint'; fake.do_GET()
        self.assertEqual(result[0][0],403)
        server=ThreadingHTTPServer(('127.0.0.1',0),handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        root=f'http://127.0.0.1:{server.server_port}'
        headers={'Authorization':'Bearer test-token','Content-Type':'application/json'}
        try:
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(root+'/api/voiceprint',timeout=3)
            self.assertEqual(error.exception.code,401)
            req=urllib.request.Request(root+'/api/voiceprint/arm',json.dumps({'count':1,'seconds':30}).encode(),headers,method='POST')
            with urllib.request.urlopen(req,timeout=3) as response: self.assertTrue(json.load(response)['armed'])
            req=urllib.request.Request(root+'/api/asr',self.pcm,headers,method='POST')
            with urllib.request.urlopen(req,timeout=3) as response: self.assertEqual(json.load(response),{'text':'合成测试'})
            shadow.executor.shutdown(wait=True)
            req=urllib.request.Request(root+'/api/voiceprint',headers=headers)
            with urllib.request.urlopen(req,timeout=3) as response:
                result=json.load(response)
                self.assertEqual(result['results'][0]['cosine_similarity'],1.0)
                self.assertFalse(result['identity_verification_enabled'])
            self.assertFalse(self.directory.exists())  # comparison does not record audio
        finally:
            server.shutdown(); server.server_close(); thread.join()


if __name__=="__main__": unittest.main()
