# Seedream for LlamaIndex

Generate or edit a Seedream image and look up the result using its task ID. [简体中文](readme/README_zh_Hans.md)

Install this package from the checked-out source with `python -m pip install .`.
The [releases page](https://github.com/AceDataCloud/SeedreamLlamaIndex/releases) hosts built distributions when available.

Copy your application API key from the [Applications console](https://platform.acedata.cloud/console/applications).
Set `ACEDATACLOUD_API_TOKEN` and allow /seedream/images and /seedream/tasks if the key restricts **Allowed APIs**.

```python
from llama_index.tools.seedream_acedatacloud import SeedreamToolSpec

spec = SeedreamToolSpec()
tools = {tool.metadata.name: tool for tool in spec.to_tool_list()}
result = tools["seedream_generate_image"].call(
    prompt="A minimalist poster of a lake", model="doubao-seedream-5-5-261028", size="2K"
)
print(result.raw_output)
spec.close()
```

The request can consume credits. Save the returned `task_id` and call `seedream_get_task` with that ID. Read URLs after the task succeeds. Check application history if the submission outcome is uncertain.
The corresponding `acall` methods support async LlamaIndex agents. Close the async client with `await spec.aclose()`.

[API guide](https://docs.acedata.cloud/en/guides/seedream/seedream_images) · [Offline consumer example](examples/offline.py)
