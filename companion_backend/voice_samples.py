"""Explicitly armed, time-limited local collection of single-user speech samples."""
import os
import array
import math
import re
import secrets
import sys
import threading
import time
import wave
from pathlib import Path


class VoiceSampleCollector:
    """Never retains audio unless armed. Does not perform speaker recognition."""
    SAMPLE_RATE = 16000
    MIN_BYTES = 2 * SAMPLE_RATE * 2  # 2 seconds, mono signed PCM16
    MAX_BYTES = 2 * SAMPLE_RATE * 8  # current device recording limit

    def __init__(self, directory, clock=None):
        self.directory = Path(directory).resolve()
        self.clock = clock or time.monotonic
        self.lock = threading.Lock()
        self.session = None
        self.remaining = 0
        self.saved = 0
        self.expires = 0.0
        self.last_error = None

    def _expire(self):
        if self.remaining and self.clock() >= self.expires:
            self.remaining = 0

    def arm(self, count=5, seconds=600):
        if type(count) is not int or not 1 <= count <= 10:
            raise ValueError("count must be between 1 and 10")
        if type(seconds) is not int or not 30 <= seconds <= 600:
            raise ValueError("seconds must be between 30 and 600")
        with self.lock:
            self.session = secrets.token_hex(16)
            self.remaining, self.saved = count, 0
            self.expires = self.clock() + seconds
            self.last_error = None
            return self._status_locked()

    def stop(self):
        with self.lock:
            self.remaining = 0
            return self._status_locked()

    def _status_locked(self):
        self._expire()
        return {"armed":self.remaining > 0, "saved":self.saved, "remaining":self.remaining,
                "expires_in_seconds":max(0,int(self.expires-self.clock())) if self.remaining else 0,
                "last_error":self.last_error}

    def status(self):
        with self.lock:
            return self._status_locked()

    def capture_if_armed(self, pcm):
        if not isinstance(pcm,bytes) or len(pcm)%2 or not self.MIN_BYTES <= len(pcm) <= self.MAX_BYTES:
            return False
        with self.lock:
            self._expire()
            if not self.remaining:
                return False
            try:
                self.directory.mkdir(parents=True,exist_ok=True)
                path = self.directory/f"enrollment-{self.session}-{self.saved+1:02d}.wav"
                descriptor = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                try:
                    with os.fdopen(descriptor,"wb") as output:
                        with wave.open(output,"wb") as audio:
                            audio.setparams((1,2,self.SAMPLE_RATE,0,"NONE","not compressed"))
                            audio.writeframes(pcm)
                except Exception:
                    try: path.unlink(missing_ok=True)
                    except OSError: pass
                    raise
                self.saved += 1
                self.remaining -= 1
                self.last_error = None
                return True
            except (OSError,ValueError,wave.Error):
                self.last_error = "sample_write_failed"
                return False

    def delete_all(self):
        """Delete only files produced by this collector; do not recurse or follow links."""
        with self.lock:
            self.remaining = 0
            removed = 0
            if self.directory.is_dir():
                for path in self.directory.iterdir():
                    if re.fullmatch(r"enrollment-[0-9a-f]{32}-\d{2}\.wav",path.name) and path.is_file() and not path.is_symlink():
                        path.unlink()
                        removed += 1
            return {"deleted":removed,"armed":False}

    def inspect_local(self):
        """Return basic signal statistics, not an identity or voice-quality verdict."""
        with self.lock:
            output=[]
            if not self.directory.is_dir():
                return output
            for path in sorted(self.directory.iterdir()):
                if not re.fullmatch(r"enrollment-[0-9a-f]{32}-\d{2}\.wav",path.name) or path.is_symlink() or not path.is_file():
                    continue
                try:
                    with wave.open(str(path),"rb") as audio:
                        if (audio.getnchannels(),audio.getsampwidth(),audio.getframerate()) != (1,2,self.SAMPLE_RATE):
                            output.append({"file":path.name,"error":"unexpected_format"}); continue
                        frames=audio.getnframes()
                        if not 0 < frames <= self.SAMPLE_RATE*8:
                            output.append({"file":path.name,"error":"invalid_duration"}); continue
                        raw=audio.readframes(frames)
                    samples=array.array("h"); samples.frombytes(raw)
                    if sys.byteorder!="little": samples.byteswap()
                    if not samples:
                        output.append({"file":path.name,"error":"empty"}); continue
                    rms=math.sqrt(sum(value*value for value in samples)/len(samples))/32768
                    output.append({"file":path.name,"duration_seconds":round(len(samples)/self.SAMPLE_RATE,2),
                        "rms_dbfs":round(20*math.log10(rms),1) if rms else None,
                        "clipped_percent":round(100*sum(abs(value)>=32760 for value in samples)/len(samples),3)})
                except (OSError,EOFError,ValueError,wave.Error):
                    output.append({"file":path.name,"error":"invalid_file"})
            return output
