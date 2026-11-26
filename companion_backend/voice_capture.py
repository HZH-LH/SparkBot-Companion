"""Local controls for explicit, limited voice enrollment sampling."""
import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from voice_samples import VoiceSampleCollector


def main():
    parser=argparse.ArgumentParser(description="在本机控制临时语音样本采集，不执行声纹识别。")
    parser.add_argument("action",choices=("start","status","inspect","stop","delete"))
    parser.add_argument("--count",type=int,default=5)
    parser.add_argument("--seconds",type=int,default=600)
    parser.add_argument("--yes",action="store_true",help="确认删除此采集器保存的全部样本")
    args=parser.parse_args()
    if args.action=="inspect":
        directory=Path(os.environ.get("COMPANION_VOICE_SAMPLE_DIR",Path(__file__).resolve().parent/"voice_samples"))
        print(json.dumps(VoiceSampleCollector(directory).inspect_local(),ensure_ascii=False,indent=2))
        return
    if args.action=="delete" and not args.yes:
        raise SystemExit("删除会清除本采集器全部样本；请明确运行 delete --yes。")
    token=os.environ.get("COMPANION_DEVICE_TOKEN","")
    if not token:
        token_path=Path(__file__).resolve().parent/".device-token"
        if token_path.is_file(): token=token_path.read_text(encoding="utf-8").strip()
    port=int(os.environ.get("COMPANION_CONTROL_PORT","8081"))
    path={"start":"/api/voice-capture/arm","status":"/api/voice-capture",
          "stop":"/api/voice-capture/stop","delete":"/api/voice-capture/samples"}[args.action]
    method={"start":"POST","status":"GET","stop":"POST","delete":"DELETE"}[args.action]
    data=json.dumps({"count":args.count,"seconds":args.seconds} if args.action=="start" else {}).encode() if method=="POST" else None
    request=urllib.request.Request(f"http://127.0.0.1:{port}{path}",data=data,
         headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"},method=method)
    try:
        with urllib.request.urlopen(request,timeout=5) as response: result=json.load(response)
    except (OSError,ValueError) as exc:
        raise SystemExit(f"无法连接本机采样控制服务：{type(exc).__name__}。请确认新版后端已启动。") from None
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.action=="start":
        print("采样已开启：请逐次唤醒机器人，每次说 3～5 秒的自然话语；结束后运行 status 查看。")
        print("请确保只有你本人说话。满次数、到期、stop 或后端重启后自动停止。")


if __name__=="__main__": main()
