"""Real provider test with generated speech; never uses user's voice or database."""
import http.client
import json
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from realtime_asr import RealtimeASR
from server import make_handler
from speech import QwenSpeech


def main():
    base=os.environ['COMPANION_MODEL_BASE_URL'];key=os.environ['COMPANION_MODEL_API_KEY']
    speech=QwenSpeech(base,key)
    first=speech.synthesize('我今天想去公园')
    second=speech.synthesize('但是没有时间')
    server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(None,'test-token',realtime_factory=lambda:RealtimeASR(base,key)))
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    results=[]
    try:
        for pause in (1.0,1.8):
            pcm=first + b'\0\0'*int(16000*pause) + second
            ended=[None]
            def blocks():
                for i in range(0,len(pcm),3200):
                    block=pcm[i:i+3200]
                    yield block
                    time.sleep(len(block)/32000)
                ended[0]=time.perf_counter()
            conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=60)
            conn.request('POST','/api/asr-stream',body=blocks(),headers={'Authorization':'Bearer test-token'},encode_chunked=True)
            response=conn.getresponse(); data=json.loads(response.read()); conn.close()
            text=data.get('text','')
            results.append({'pause_seconds':pause,'http_status':response.status,
                'after_audio_ms':round((time.perf_counter()-ended[0])*1000),
                'first_part_present':'公园' in text,'second_part_present':'没有时间' in text})
    finally:
        server.shutdown();server.server_close();worker.join()
    path=Path(__file__).parent/'results/realtime_synthetic.json'
    path.write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(results,ensure_ascii=False))


if __name__=='__main__':main()
