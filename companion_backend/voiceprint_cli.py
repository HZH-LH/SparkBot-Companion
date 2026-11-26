"""Local-only experimental enrollment and similarity inspection."""
import argparse
import json
import os
import urllib.request
from pathlib import Path
from voiceprint import (PROFILE, VoiceprintEngine, VoiceprintError, cosine, load_profile,
                        read_pcm, sample_paths, save_profile)


def main():
    parser = argparse.ArgumentParser(description='本机实验性声纹注册与相似度比较；不用于身份认证。')
    parser.add_argument('action', choices=('enroll', 'compare', 'status', 'delete', 'live-start', 'live-status', 'live-stop'))
    parser.add_argument('--wav', type=Path, help='compare 使用的独立 16kHz 单声道 PCM WAV')
    parser.add_argument('--holdout', type=int, default=2, help='注册时保留多少段不用于构建模板')
    parser.add_argument('--yes', action='store_true', help='确认删除本机声纹模板')
    parser.add_argument('--count', type=int, default=3, help='实时比较次数（1 至 10）')
    parser.add_argument('--seconds', type=int, default=600, help='实时比较有效期（30 至 600 秒）')
    args = parser.parse_args()
    try:
        if args.action.startswith('live-'):
            token = os.environ.get('COMPANION_DEVICE_TOKEN', '')
            token_path = Path(__file__).resolve().parent / '.device-token'
            if not token and token_path.is_file():
                token = token_path.read_text(encoding='utf8').strip()
            port = int(os.environ.get('COMPANION_CONTROL_PORT', '8081'))
            suffix = {'live-start': '/arm', 'live-status': '', 'live-stop': '/stop'}[args.action]
            method = 'GET' if args.action == 'live-status' else 'POST'
            body = json.dumps({'count': args.count, 'seconds': args.seconds}).encode() if method == 'POST' else None
            req = urllib.request.Request(f'http://127.0.0.1:{port}/api/voiceprint{suffix}', data=body,
                headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'}, method=method)
            try:
                with urllib.request.urlopen(req, timeout=5) as response:
                    print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
            except (OSError, ValueError) as exc:
                raise VoiceprintError('实时比较服务未启用或不可用，请检查后端配置') from exc
            return
        if args.action == 'status':
            if PROFILE.exists():
                load_profile()
                print(json.dumps({'enrolled': True, 'identity_verification_enabled': False}, ensure_ascii=False))
            else:
                print(json.dumps({'enrolled': False, 'identity_verification_enabled': False}, ensure_ascii=False))
            return
        if args.action == 'delete':
            if not args.yes:
                raise VoiceprintError('删除模板请显式添加 --yes；音频样本需要另行删除')
            if PROFILE.is_symlink():
                raise VoiceprintError('不删除模板符号链接')
            existed = PROFILE.exists()
            PROFILE.unlink(missing_ok=True)
            print(json.dumps({'template_deleted': existed, 'audio_samples_deleted': False}, ensure_ascii=False))
            return
        engine = VoiceprintEngine()
        if args.action == 'compare':
            if not args.wav:
                raise VoiceprintError('请通过 --wav 指定独立音频')
            vector, quality = engine.embed(read_pcm(args.wav))
            print(json.dumps({'cosine_similarity': round(cosine(vector, load_profile()), 4),
                              'signal': quality, 'decision': '未设阈值，不进行身份判定'}, ensure_ascii=False, indent=2))
            return
        paths = sample_paths()
        if args.holdout < 1 or len(paths) - args.holdout < 3:
            raise VoiceprintError('至少需要 3 段注册音频及 1 段独立留出音频')
        vectors, info = [], []
        for path in paths:
            vector, quality = engine.embed(read_pcm(path))
            vectors.append(vector)
            info.append(quality)
        training = vectors[:-args.holdout]
        save_profile(training)
        profile = load_profile()
        print(json.dumps({'enrollment_count': len(training), 'holdout_count': args.holdout,
                          'enrollment_signal': info[:-args.holdout],
                          'holdout': [{'cosine_similarity': round(cosine(v, profile), 4), 'signal': q}
                                      for v, q in zip(vectors[-args.holdout:], info[-args.holdout:])],
                          'decision': '留出样本只能初步检查一致性；未设阈值，不进行身份判定'},
                         ensure_ascii=False, indent=2))
    except VoiceprintError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == '__main__':
    main()
