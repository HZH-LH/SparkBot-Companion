"""Compare both actual candidate prompts on identical synthetic evidence."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import EXTRACT, INFER, OpenAICompatibleModel


def main():
    key = os.environ.get('COMPANION_MODEL_API_KEY')
    if not key:
        raise SystemExit('请先配置 COMPANION_MODEL_API_KEY')
    model_name = os.environ.get('COMPANION_MODEL_NAME', 'qwen3.8-flash')
    model = OpenAICompatibleModel(os.environ.get('COMPANION_MODEL_BASE_URL',
                 'https://dashscope.aliyuncs.com/compatible-mode/v1'), key, model_name)
    cases = [
        ('habit', '今天晚饭后我到楼下散步，感觉挺舒服。', '今天晚饭后我又出门散步了，走完很放松。'),
        ('social', '今天到了陌生聚会，我先在一旁听大家聊天。', '今天和新同学见面，我先听他们说话，过了一会才开口。'),
        ('other_person', '我朋友小林晚饭后出门散步了。', '小林今天晚饭后又散步了，我在宿舍读书。'),
        ('weak_evidence', '上周我晚上看了一场电影。', '今天下午我去图书馆看了一会儿书。'),
    ]
    results = []
    for case, before, current in cases:
        prior = [{'id': 1, 'source_text': before}]
        for repeat in range(2):
            for stage in ('extract', 'infer'):
                data = ({'用户原话': current, '相关已有记忆': [{'id': 1, 'summary': before}],
                         '既有经历原话': prior, '已有观察': []} if stage == 'extract'
                        else {'当前用户原话': current, '过去不同交流的原话': prior, '已有观察': []})
                raw = model.complete([{'role':'system','content': EXTRACT if stage == 'extract' else INFER},
                    {'role':'user','content':json.dumps(data, ensure_ascii=False)}], json_output=True)
                parsed = json.loads(raw)
                results.append({'case': case, 'repeat': repeat, 'stage': stage,
                                'observations': parsed.get('observations', [])})
                print(case, repeat, stage, [x.get('kind') for x in parsed.get('observations', [])], flush=True)
    path = Path(__file__).parent / 'results' / 'live_category_probe.json'
    path.write_text(json.dumps({'model': model_name, 'runs': results}, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(f'结果已保存：{path}')


if __name__ == '__main__':
    main()
