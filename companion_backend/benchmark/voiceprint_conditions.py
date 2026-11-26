"""Paired, local-only signal-condition experiment; no identity decisions."""
import hashlib
import json
import random
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceprint import VoiceprintEngine, VoiceprintError, average_embedding, cosine, read_pcm, sample_paths, PROFILE
from ascend_voiceprint import fetch_page, get_audio


def alternate(primary):
    import sherpa_onnx
    path = Path(__file__).resolve().parents[1] / '.speaker_assets/campplus_cn.onnx'
    if hashlib.sha256(path.read_bytes()).hexdigest() != 'e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25':
        raise ValueError('model hash mismatch')
    engine = VoiceprintEngine.__new__(VoiceprintEngine)
    engine.np = primary.np
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=2, provider='cpu')
    if not config.validate(): raise ValueError('invalid model')
    engine.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
    engine.lock = threading.Lock()
    return engine


def most_energy_crop(np, audio, seconds):
    length = int(seconds * 16000)
    if len(audio) <= length: return audio
    # Use contiguous windows, never select speech solely by model score.
    starts = range(0, len(audio) - length + 1, 1600)
    start = max(starts, key=lambda i: float(np.mean(audio[i:i+length] ** 2)))
    return audio[start:start+length]


def experimental_embed(engine, pcm, gain):
    np = engine.np
    audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
    if gain:
        rms = float(np.sqrt(np.mean(audio * audio)))
        peak = float(np.max(np.abs(audio)))
        if rms > 0 and peak > 0:
            audio *= min(10.0, 0.05/rms, 0.9/peak)
    with engine.lock:
        stream = engine.extractor.create_stream()
        stream.accept_waveform(sample_rate=16000, waveform=audio)
        stream.input_finished()
        if not engine.extractor.is_ready(stream):
            raise ValueError('model_not_ready')
        return [float(x) for x in engine.extractor.compute(stream)]


def main():
    engine = VoiceprintEngine(); np = engine.np
    engines = {'wespeaker': engine, 'campplus': alternate(engine)}
    paths = sample_paths()[:5]
    if len(paths) < 5: raise ValueError('five samples needed')
    profiles = {name: average_embedding([model.embed(read_pcm(p))[0] for p in paths[:3]]) for name,model in engines.items()}
    # Two user holdouts and two public speakers with three clips each.
    groups = {}
    for offset in (0, 200, 400, 600, 800, 1000, 1200):
        for wrapper in fetch_page(offset):
            row = wrapper['row']
            if row['language'] == 'zh' and 3 <= row['duration'] <= 7:
                groups.setdefault(str(row['original_speaker_id']), []).append(row)
    ids = [key for key in sorted(groups) if len(groups[key]) >= 3][:2]
    if len(ids) != 2: raise ValueError('insufficient public speakers')
    rng = random.Random(1126)
    public = [get_audio(row) for speaker in ids for row in rng.sample(groups[speaker], 3)]
    samples = [('owner', read_pcm(p)) for p in paths[3:]] + [('public', b) for b in public]
    records = []
    for label, pcm in samples:
        full = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        for duration in (0.8, 1.2, 3.0):
            cropped = most_energy_crop(np, full, duration)
            for db in (0, -18):
                conditioned = np.clip(cropped * (10 ** (db/20)), -1, 0.9999)
                data = (conditioned * 32767).astype('<i2').tobytes()
                for name, model in engines.items():
                    entry = {'group': label, 'duration': duration, 'attenuation_db': db, 'model': name}
                    try:
                        v, _ = model.embed(data)
                        entry['existing_score'] = round(cosine(v, profiles[name]), 4)
                    except VoiceprintError as e:
                        entry['existing_error'] = e.code
                    for method in ('raw', 'normalized'):
                        try:
                            v = experimental_embed(model, data, method == 'normalized')
                            entry[method+'_score'] = round(cosine(v, profiles[name]),4)
                        except Exception:
                            entry[method+'_error'] = 'model_failed'
                    records.append(entry)
    out = PROFILE.parent / 'conditions_evaluation.json'
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf8')
    for name in engines:
        for duration in (0.8, 1.2, 3.0):
            for db in (0, -18):
                subset=[x for x in records if x['model']==name and x['duration']==duration and x['attenuation_db']==db]
                print(name, duration, db, 'current_fail',sum('existing_error' in x for x in subset),
                      'owner_normalized', [x.get('normalized_score') for x in subset if x['group']=='owner'],
                      'public_max', max(x.get('normalized_score',-1) for x in subset if x['group']=='public'), flush=True)
    print('结果仅供实验，未改变设备模型和阈值。')


if __name__ == '__main__': main()
