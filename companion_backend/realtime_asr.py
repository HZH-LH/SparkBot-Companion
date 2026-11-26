"""Experimental Qwen realtime ASR client, manual commit; not yet wired to ESP32."""
import base64
import json
from urllib.parse import urlsplit


class RealtimeASRError(Exception):
    pass


class RealtimeASR:
    def __init__(self, base_url, api_key, model='qwen3-asr-flash-realtime'):
        import websocket
        host = urlsplit(base_url).netloc
        if not host.endswith('.aliyuncs.com') or not api_key:
            raise RealtimeASRError('invalid endpoint or credentials')
        self.ws = websocket.create_connection(f'wss://{host}/api-ws/v1/realtime?model={model}',
            header=['Authorization: Bearer ' + api_key, 'OpenAI-Beta: realtime=v1'], timeout=15)
        self.closed = False
        try:
            self._send({'type':'session.update','session':{'modalities':['text'], 'input_audio_format':'pcm',
                        'sample_rate':16000, 'input_audio_transcription':{'language':'zh'}, 'turn_detection':None}})
            while True:
                event = self._receive()
                if event.get('type') == 'session.updated': break
                if event.get('type') == 'error': raise RealtimeASRError('session rejected')
        except Exception:
            self.close()
            raise

    def _send(self, data):
        self.ws.send(json.dumps(data, ensure_ascii=False))

    def _receive(self):
        result = self.ws.recv()
        if not result: raise RealtimeASRError('connection closed')
        return json.loads(result)

    def append(self, pcm):
        if not isinstance(pcm, bytes) or not pcm or len(pcm) % 2 or len(pcm) > 32000:
            raise ValueError('invalid PCM chunk')
        self._send({'type':'input_audio_buffer.append','audio':base64.b64encode(pcm).decode('ascii')})

    def finish(self):
        self._send({'type':'input_audio_buffer.commit'})
        self._send({'type':'session.finish'})
        final = None
        while True:
            event = self._receive()
            kind = event.get('type')
            if kind == 'conversation.item.input_audio_transcription.completed':
                final = event.get('transcript')
            elif kind == 'error' or kind == 'conversation.item.input_audio_transcription.failed':
                raise RealtimeASRError('recognition failed')
            elif kind == 'session.finished':
                if not isinstance(final, str): raise RealtimeASRError('missing final transcript')
                return final

    def close(self):
        if not self.closed:
            self.closed = True
            self.ws.close()
