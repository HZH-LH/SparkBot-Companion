"""Prepare local ESP-IDF test configuration from the connected Windows Wi-Fi."""
import json
import os
import re
import secrets
import subprocess
from pathlib import Path


def netsh(*args):
    raw = subprocess.check_output(["netsh", "wlan", *args])
    for encoding in ("utf-8", "gbk", "mbcs"):
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            pass
    raise RuntimeError("无法读取无线网络信息")


def main():
    interface = netsh("show", "interfaces")
    match = re.search(r"^\s*SSID\s*:\s*(.+?)\s*$", interface, re.M)
    if not match:
        raise SystemExit("未找到已连接 Wi-Fi，请先连接手机热点。")
    ssid = match.group(1)
    alias_match = re.search(r"^\s*(?:Name|名称)\s*:\s*(.+?)\s*$", interface, re.M | re.I)
    if not alias_match:
        raise SystemExit("无法确定 Wi-Fi 网卡名称。")
    profile = netsh("show", "profile", "name=" + ssid, "key=clear")
    password_match = re.search(r"^\s*(?:Key Content|关键内容)\s*:\s*(.+?)\s*$", profile, re.M | re.I)
    if not password_match:
        raise SystemExit("无法读取此热点的已保存密码，请在本机 menuconfig 中设置 Wi-Fi。")
    password = password_match.group(1)
    env = dict(os.environ, SPARKBOT_WIFI_INTERFACE=alias_match.group(1))
    pwsh = "pwsh"
    result = subprocess.check_output([pwsh, "-NoProfile", "-Command", "(Get-NetIPAddress -InterfaceAlias $env:SPARKBOT_WIFI_INTERFACE -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '169.254.*' } | Select-Object -First 1 -ExpandProperty IPAddress)"], env=env)
    ip = result.decode("utf-8").strip()
    if not re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", ip):
        raise SystemExit("无法读取热点 Wi-Fi 的 IPv4 地址。")
    root = Path(__file__).resolve().parent
    project = root.parent / "esp_sparkbot" / "example" / "factory_demo_v1"
    token_file = root / ".device-token"
    if not token_file.exists():
        token_file.write_text(secrets.token_urlsafe(32), encoding="utf-8")
    token = token_file.read_text(encoding="utf-8").strip()
    config = (project / "sdkconfig").read_text(encoding="utf-8")
    values = {
        "COMPANION_BACKEND_ENABLED": "y",
        "COMPANION_BACKEND_URL": json.dumps(f"http://{ip}:8080/api/chat"),
        "COMPANION_BACKEND_TOKEN": json.dumps(token),
        "EXAMPLE_WIFI_SSID": json.dumps(ssid, ensure_ascii=False),
        "EXAMPLE_WIFI_PASSWORD": json.dumps(password, ensure_ascii=False),
        "BAIDU_AUDIO_ACCESS_TOKEN": '"token"',
        "BAIDU_LLM_ACCESS_TOKEN": '"token"',
    }
    for name, value in values.items():
        pattern = rf"(?m)^(?:CONFIG_{name}=.*|# CONFIG_{name} is not set)\r?\n?"
        config = re.sub(pattern, "", config)
        config += f"\nCONFIG_{name}={value}\n"
    (project / "sdkconfig.companion").write_text(config, encoding="utf-8")
    safe = config.replace("CONFIG_ESPTOOLPY_FLASHFREQ_120M=y", "# CONFIG_ESPTOOLPY_FLASHFREQ_120M is not set")
    safe = safe.replace("# CONFIG_ESPTOOLPY_FLASHFREQ_80M is not set", "CONFIG_ESPTOOLPY_FLASHFREQ_80M=y")
    safe = safe.replace("CONFIG_SPIRAM_SPEED_120M=y", "# CONFIG_SPIRAM_SPEED_120M is not set")
    safe = safe.replace("# CONFIG_SPIRAM_SPEED_80M is not set", "CONFIG_SPIRAM_SPEED_80M=y").replace("CONFIG_SPIRAM_SPEED=120", "CONFIG_SPIRAM_SPEED=80")
    (project / "sdkconfig.diagnostic").write_text(safe, encoding="utf-8")
    debug = safe.replace("CONFIG_ESP_CONSOLE_UART_DEFAULT=y", "# CONFIG_ESP_CONSOLE_UART_DEFAULT is not set")
    debug = debug.replace("# CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG is not set", "CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y")
    debug = debug.replace("# CONFIG_ESP_CONSOLE_SECONDARY_NONE is not set", "CONFIG_ESP_CONSOLE_SECONDARY_NONE=y")
    debug = debug.replace("CONFIG_ESP_CONSOLE_SECONDARY_USB_SERIAL_JTAG=y", "# CONFIG_ESP_CONSOLE_SECONDARY_USB_SERIAL_JTAG is not set")
    (project / "sdkconfig.debugusb").write_text(debug, encoding="utf-8")
    optimized_path = project / "sdkconfig.optimized"
    optimized = optimized_path.read_text(encoding="utf-8") if optimized_path.exists() else debug
    for name, value in values.items():
        pattern = rf"(?m)^(?:CONFIG_{name}=.*|# CONFIG_{name} is not set)\r?\n?"
        optimized = re.sub(pattern, "", optimized)
        optimized += f"\nCONFIG_{name}={value}\n"
    if not re.search(r"(?m)^CONFIG_COMPANION_VAD_SILENCE_MS=", optimized):
        optimized += "\nCONFIG_COMPANION_VAD_SILENCE_MS=2000\n"
    optimized_path.write_text(optimized, encoding="utf-8")
    (root / ".test-network.json").write_text(json.dumps({"host": ip}, ensure_ascii=False), encoding="utf-8")
    print(f"测试 Wi-Fi：{ssid}；后端地址：http://{ip}:8080")
    print("已更新独立测试配置、优化版配置及设备令牌；文件及固件含 Wi-Fi 凭据，请勿分享。")


if __name__ == "__main__":
    main()
