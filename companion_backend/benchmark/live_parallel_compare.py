"""Paired synthetic scenarios with identical seeded histories; never uses user data."""
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import CompanionService, OpenAICompatibleModel
from test_server import ScriptedModel


class SeedModel(ScriptedModel):
    def complete(self, messages, json_output=False):
        if json_output and '值得未来陪伴' in messages[0]['content']:
            text = json.loads(messages[-1]['content'])['用户原话']
            return json.dumps({'memories': [{'summary': text, 'kind': 'experience',
                                'status': '已发生', 'evidence': text}], 'observations': []}, ensure_ascii=False)
        return super().complete(messages, json_output)


class MeasuredModel(OpenAICompatibleModel):
    def __init__(self, *args, forced=False):
        super().__init__(*args)
        self.entries = []
        self.lock = threading.Lock()
        self.forced = forced
        self.extracted = threading.Event()

    def complete(self, messages, json_output=False):
        system = messages[0]['content']
        name = next((stage for needle, stage in [('值得未来陪伴','extract'), ('观察候选提取器','infer'),
                    ('记忆检索器','select'), ('事实核对器','verify'), ('核对复审员','review'),
                    ('修正陪伴机器人','repair')] if needle in system), 'generate')
        start = time.monotonic()
        try:
            result = super().complete(messages, json_output)
            if self.forced and name == 'extract':
                data = json.loads(result)
                data['observations'] = []
                result = json.dumps(data, ensure_ascii=False)
                self.extracted.set()
            if self.forced and name == 'generate':
                self.extracted.wait(15)
            return result
        finally:
            end = time.monotonic()
            with self.lock:
                self.entries.append({'stage': name, 'start': start, 'end': end, 'ms': round(1000*(end-start))})


def main():
    key = os.environ.get('COMPANION_MODEL_API_KEY')
    if not key:
        raise SystemExit('请先配置 COMPANION_MODEL_API_KEY')
    base = os.environ.get('COMPANION_MODEL_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
    model_name = os.environ.get('COMPANION_MODEL_NAME', 'qwen3.8-flash')
    forced = '--force-fallback' in sys.argv
    now = [datetime(2026, 11, 20, 12, tzinfo=timezone.utc)]
    scenarios = [
        ('habit', '今天晚饭后我到楼下散步，感觉挺舒服。', '今天晚饭后我又出门散步了，走完很放松。'),
        ('social', '今天到了陌生聚会，我先在一旁听大家聊天。', '今天和新同学见面，我先听他们说话，过了一会才开口。'),
        ('other_person', '我朋友小林晚饭后经常出去散步。', '小林今天晚饭后又去散步了，我在宿舍读书。'),
        ('mood', '今天晚饭后我到楼下散步，感觉挺舒服。', '今天散步时我心情特别难过，现在不想说话。'),
    ]
    output = {'model': model_name, 'forced_fallback_and_alignment': forced,
              'note': '合成数据；两组独立模型采样，差异不能直接归因于并行。强制模式移除提取候选并等待提取完成，不能用于真实延迟比较。', 'runs': []}
    with tempfile.TemporaryDirectory(prefix='paired-memory-') as folder:
        for case, before, current in scenarios:
            now[0] = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
            seedpath = Path(folder) / f'{case}-seed.db'
            seed = CompanionService(seedpath, SeedModel(), clock=lambda: now[0])
            seed.chat('old', 'seed', before)
            now[0] += timedelta(days=3)
            for parallel in (False, True):
                target = Path(folder) / f'{case}-{parallel}.db'
                with seed.connect() as source, closing(sqlite3.connect(target)) as dest:
                    source.backup(dest)
                model = MeasuredModel(base, key, model_name, forced=forced)
                service = CompanionService(target, model, clock=lambda: now[0], parallel_observation=parallel)
                t0 = time.monotonic()
                reply = service.chat('new', 'current', current)
                elapsed = round(1000*(time.monotonic()-t0))
                entries = model.entries
                overlaps = any(i['start'] < v['end'] and v['start'] < i['end']
                               for i in entries if i['stage'] == 'infer'
                               for v in entries if v['stage'] in ('verify','review','repair'))
                candidates = service.list_profile_candidates()
                output['runs'].append({'case': case, 'parallel': parallel, 'ms': elapsed,
                    'reply': reply['reply'], 'candidates': candidates,
                    'memories': service.list_memories(), 'infer_overlapped_verification': overlaps,
                    'stages': [{'stage': e['stage'], 'ms': e['ms']} for e in entries]})
                print(f'{case} parallel={parallel} {elapsed}ms overlap={overlaps}', flush=True)
    path = Path(__file__).parent / 'results' / ('live_parallel_forced.json' if forced else 'live_parallel_compare.json')
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'结果已保存：{path}')


if __name__ == '__main__':
    main()
