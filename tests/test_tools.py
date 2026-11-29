import json
import runpy
import socket
from pathlib import Path

import httpx
import pytest

from llama_index.tools.seedream_acedatacloud import SeedreamToolSpec

BASE_URL = "https://api.acedata.cloud"
SUBMIT = "/seedream/images"
RETRIEVE = "/seedream/tasks"
TASK = "existing-task-id"


@pytest.fixture(autouse=True)
def forbid_socket(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)


@pytest.fixture
async def spec():
    tool_spec = SeedreamToolSpec(api_token="fixture-application-key")
    yield tool_spec
    tool_spec.close()
    await tool_spec.aclose()


async def test_offline_consumer():
    await runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "offline.py"))["main"]()


def test_application_key_validation(monkeypatch):
    monkeypatch.setenv("ACEDATACLOUD_API_TOKEN", "")
    with pytest.raises(ValueError, match="ACEDATACLOUD_API_TOKEN"):
        SeedreamToolSpec()
    with pytest.raises(ValueError, match="raw application API key"):
        SeedreamToolSpec(api_token="Bearer fixture-key")


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({}, "not_found"),
        ({"id": TASK, "response": None}, "pending"),
        ({"id": TASK, "response": {"state": "failed", "error": {"code": "bad_request"}}}, "failed"),
    ],
)
def test_task_status(spec, respx_mock, payload, status):
    respx_mock.post(BASE_URL + RETRIEVE).mock(return_value=httpx.Response(200, json=payload))
    result = spec.seedream_get_task(TASK)
    assert result["status"] == status
    assert result["media_urls"] == []


def test_rejects_mismatched_task_id(spec, respx_mock):
    respx_mock.post(BASE_URL + RETRIEVE).mock(return_value=httpx.Response(200, json={"id": "different-task-id"}))
    with pytest.raises(ValueError, match="ID differs"):
        spec.seedream_get_task(TASK)


async def test_async_submit_is_once(spec, respx_mock):
    endpoint = respx_mock.post(BASE_URL + SUBMIT).mock(return_value=httpx.Response(202, json={"task_id": TASK}))
    assert (
        await spec.aseedream_generate_image(
            prompt="A minimalist poster of a lake", model="doubao-seedream-5-5-261028", size="2K"
        )
    )["task_id"] == TASK
    assert endpoint.call_count == 1


def test_submit_without_task_id_has_unknown_outcome(spec, respx_mock):
    endpoint = respx_mock.post(BASE_URL + SUBMIT).mock(return_value=httpx.Response(202, json={}))
    with pytest.raises(RuntimeError, match="Inspect request history"):
        spec.seedream_generate_image(
            prompt="A minimalist poster of a lake", model="doubao-seedream-5-5-261028", size="2K"
        )
    assert endpoint.call_count == 1


def test_reference_image_passthrough(spec, respx_mock):
    endpoint = respx_mock.post(BASE_URL + SUBMIT).mock(return_value=httpx.Response(200, json={"task_id": TASK}))
    urls = ["https://example.test/reference.png"]
    spec.seedream_generate_image("Change the sky", "doubao-seedream-5-0-260128", "2K", image_urls=urls)
    body = json.loads(endpoint.calls.last.request.content)
    assert body["image"] == urls and body["size"] == "2K"
    with pytest.raises(ValueError, match="embedded credentials"):
        spec.seedream_generate_image(
            "Change the sky",
            "doubao-seedream-5-0-260128",
            "2K",
            image_urls=["https://user:pass@example.test/image.png"],
        )
    assert endpoint.call_count == 1
