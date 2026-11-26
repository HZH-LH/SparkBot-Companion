# SparkBot Companion — code snapshot

基于 ESP-SparkBot 的陪伴机器人开发快照，包含 ESP32 固件和 Python 后端的当前源码：单用户记忆、语音识别与合成、连续对话、实验性流式识别及声纹研究。

- `esp_sparkbot/example/factory_demo_v1/`：主要固件及其源码依赖。
- `companion_backend/`：本地记忆、语音服务与测试代码。
- `esp_sparkbot/`：上游示例与相关源码。上游项目：[ESP-Friends/esp_sparkbot](https://gitee.com/esp-friends/esp_sparkbot)。

**本仓库按要求仅发布源码和文本配置。** 3D 模型、音频、图片、数据集、预编译库及其他非代码资源没有包含；部分示例或固件构建需要从上游项目自行补齐，不能保证直接克隆后即可完整构建。上游 openai-realtime-demo 的 libpeer 子模块亦需按其上游项目获取。原项目的许可证与第三方代码许可证保留在对应目录，使用时请分别查阅。

不包含用户数据库、录音、声纹、设备令牌、API 密钥或本地配置。运行前请自行通过环境变量或本地配置提供服务地址与凭据；**不要提交凭据或个人对话**。本项目是研究原型，尚未保证准确性或安全性，勿直接用于身份认证。

后端可在 `companion_backend` 下运行 `python server.py`；使用前请配置 `COMPANION_MODEL_API_KEY`、`COMPANION_MODEL_BASE_URL`、`COMPANION_DEVICE_TOKEN` 等环境变量。流式语音额外依赖 `websocket-client`，声纹模块有额外依赖。
