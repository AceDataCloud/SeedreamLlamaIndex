# LlamaIndex Seedream 工具

生成或编辑 Seedream 图像，再通过任务 ID 获取结果。 [English](../README.md)

从源码目录运行 `python -m pip install .`。在[应用控制台](https://platform.acedata.cloud/console/applications)复制应用 API Key 并设置 `ACEDATACLOUD_API_TOKEN`。
如 API Key 限制调用范围，请勾选 /seedream/images and /seedream/tasks。

通过 `from llama_index.tools.seedream_acedatacloud import SeedreamToolSpec` 导入。
实例化后调用 `to_tool_list()` 注册到 LlamaIndex，再使用 `seedream_generate_image`。
调用可能消耗积分。运行示例见[英文说明](../README.md)和[离线脚本](../examples/offline.py)。
