"""Limited public-domain-shift benchmark; user audio/embeddings never leave this PC."""
import concurrent.futures
import io
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voiceprint import PROFILE, VoiceprintEngine, average_embedding, cosine, load_profile

BASE = 'https://datasets-server.huggingface.co/rows?dataset=CAiRE%2FASCEND&config=main&split=test&length=100&offset='


def fetch_page(offset):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE + str(offset), timeout=30) as response:
                return json.load(response)['rows']
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(.5 * (attempt + 1))


def get_audio(row):
    url = row['audio'][0]['src']
    if urllib.parse.urlsplit(url).hostname != 'datasets-server.huggingface.co':
        raise ValueError('unexpected dataset host')
    with urllib.request.urlopen(url, timeout=40) as response:
        raw = response.read(500000)
    with wave.open(io.BytesIO(raw), 'rb') as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError('unexpected dataset audio format')
        count = wav.getnframes()
        if not 16000 <= count <= 128000:
            raise ValueError('unexpected dataset duration')
        return wav.readframes(count)


def error_rates(genuine, impostor, threshold):
    return {'false_reject': sum(s < threshold for s in genuine)/len(genuine),
            'false_accept': sum(s >= threshold for s in impostor)/len(impostor)}


def main():
    # Pseudonymized dataset IDs only; never send the local enrollment profile.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(fetch_page, range(0, 1400, 100)))
    eligible = defaultdict(list)
    for page in pages:
        for wrapper in page:
            row = wrapper['row']
            if row['language'] == 'zh' and 3 <= row['duration'] <= 7:
                eligible[str(row['original_speaker_id'])].append(row)
    candidates = [k for k, rows in eligible.items() if len(rows) >= 8]
    if len(candidates) < 2:
        raise SystemExit('公开数据中符合条件的说话人不足')
    rng = random.Random(20261125)
    selected = {speaker: rng.sample(eligible[speaker], 8) for speaker in sorted(candidates)[:2]}
    engine = VoiceprintEngine()
    owner = load_profile()
    embeddings = {}
    for index, (speaker, rows) in enumerate(selected.items(), 1):
        embeddings[speaker] = []
        for row in rows:
            vector, _ = engine.embed(get_audio(row))
            embeddings[speaker].append(vector)
        print(f'已完成公开说话人 {index}/2 的 8 段音频', flush=True)
    speakers = list(embeddings)
    # Disjoint utterances for calibration and testing; speakers and session are
    # shared, so this is not a speaker-independent or cross-device evaluation.
    scores = {'dev': {'genuine': [], 'impostor': []}, 'test': {'genuine': [], 'impostor': []}}
    for split, positions in [('dev', range(0,4)), ('test', range(4,8))]:
        for speaker in speakers:
            vectors = [embeddings[speaker][i] for i in positions]
            for i in range(len(vectors)):
                for j in range(i+1, len(vectors)):
                    scores[split]['genuine'].append(cosine(vectors[i], vectors[j]))
        for i in positions:
            for j in positions:
                scores[split]['impostor'].append(cosine(embeddings[speakers[0]][i], embeddings[speakers[1]][j]))
    options = [i/1000 for i in range(-1000,1001)]
    threshold = min(options, key=lambda t: (abs(error_rates(**scores['dev'], threshold=t)['false_reject'] -
                                                      error_rates(**scores['dev'], threshold=t)['false_accept']),
                                            sum(error_rates(**scores['dev'], threshold=t).values())))
    owner_negatives = [cosine(owner, v) for vectors in embeddings.values() for v in vectors]
    result = {'dataset': 'CAiRE/ASCEND', 'split': 'test', 'dataset_url': 'https://huggingface.co/datasets/CAiRE/ASCEND',
              'license': 'CC-BY-SA-4.0', 'speakers': len(speakers), 'utterances': 16,
              'selection': 'fixed random sample of 3-7 second zh utterances from first two eligible speakers',
              'caveat': '两名公开说话人，不同于用户设备；同一会话内分割，不可用于部署阈值或推断总体准确率',
              'public_calibration_threshold': threshold,
              'public_dev': error_rates(**scores['dev'], threshold=threshold),
              'public_test': error_rates(**scores['test'], threshold=threshold),
              'public_test_pair_counts': {k: len(v) for k,v in scores['test'].items()},
              'owner_vs_public': {'count': len(owner_negatives), 'min': min(owner_negatives),
                                  'median': statistics.median(owner_negatives), 'max': max(owner_negatives),
                                  'above_public_threshold': sum(x >= threshold for x in owner_negatives)}}
    path = PROFILE.parent / 'ascend_evaluation.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
