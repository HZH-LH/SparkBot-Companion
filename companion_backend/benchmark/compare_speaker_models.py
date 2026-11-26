"""Small paired model comparison; user audio stays local, no model switch."""
import concurrent.futures
import hashlib
import json
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceprint import VoiceprintEngine, average_embedding, cosine, read_pcm, sample_paths, PROFILE
from ascend_voiceprint import fetch_page, get_audio

ALT = Path(__file__).resolve().parents[1] / '.speaker_assets' / 'campplus_cn.onnx'
ALT_SHA = 'e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25'


def main():
    if hashlib.sha256(ALT.read_bytes()).hexdigest() != ALT_SHA:
        raise SystemExit('CAM++ 文件校验失败')
    primary = VoiceprintEngine()
    # Reuse the exact same validated PCM pipeline; only the model changes.
    import sherpa_onnx
    alternate = VoiceprintEngine.__new__(VoiceprintEngine)
    alternate.np = primary.np
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(ALT), num_threads=2, provider='cpu')
    if not config.validate():
        raise SystemExit('CAM++ 模型配置失败')
    alternate.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
    alternate.lock = threading.Lock()
    models = {'wespeaker': primary, 'campplus': alternate}
    samples = sample_paths()
    if len(samples) < 5:
        raise SystemExit('需要至少 5 段原始本人音频，其中 2 段留出')
    samples = samples[:5]
    profiles, result = {}, {}
    for name, engine in models.items():
        vectors = [engine.embed(read_pcm(path))[0] for path in samples]
        profiles[name] = average_embedding(vectors[:3])
        result[name] = {'owner_holdout': [round(cosine(profiles[name], v),4) for v in vectors[3:]],
                        'public_other': [], 'processing_ms': []}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(fetch_page, range(0, 1400, 100)))
    groups = {}
    for page in pages:
        for wrapper in page:
            row = wrapper['row']
            if row['language'] == 'zh' and 3 <= row['duration'] <= 7:
                groups.setdefault(str(row['original_speaker_id']), []).append(row)
    speakers = [key for key in sorted(groups) if len(groups[key]) >= 4][:2]
    if len(speakers) != 2:
        raise SystemExit('符合条件的公开说话人不足')
    # Same public clips and preprocessing for each model; no user audio upload.
    for index, speaker in enumerate(speakers, 1):
        for row in groups[speaker][:4]:
            pcm = get_audio(row)
            for name, engine in models.items():
                started = time.perf_counter()
                vector, _ = engine.embed(pcm)
                result[name]['processing_ms'].append(round(1000*(time.perf_counter()-started)))
                result[name]['public_other'].append(round(cosine(profiles[name], vector),4))
        print(f'完成公开说话人 {index}/2', flush=True)
    for model in result.values():
        model['median_processing_ms'] = statistics.median(model['processing_ms'])
    result['caveat'] = '同日 3 段注册、2 段留出；仅两名异设备公开说话人，不能用于选择部署阈值'
    path = PROFILE.parent / 'model_comparison.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
