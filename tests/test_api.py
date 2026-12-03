"""Tests for the HTTP client without network access or Home Assistant."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


def load_api(session):
    def module(name, **attributes):
        stub = ModuleType(name)
        stub.__dict__.update(attributes)
        sys.modules[name] = stub
        return stub

    class ClientError(Exception):
        pass

    module("aiohttp", ClientError=ClientError, ClientTimeout=lambda **kwargs: kwargs)
    module("homeassistant")
    module("homeassistant.core", HomeAssistant=object)
    module("homeassistant.helpers")
    module("homeassistant.helpers.aiohttp_client", async_get_clientsession=lambda hass: session)
    module("_test_openrouter")
    module("_test_openrouter.const", APP_CATEGORIES="test", APP_TITLE="test", APP_URL="https://example.com")
    path = Path(__file__).parent.parent / "custom_components" / "openrouter_nativesdk" / "api.py"
    spec = importlib.util.spec_from_file_location("_test_openrouter.api", path)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api, ClientError


class Response:
    def __init__(self, status, data):
        self.status = status
        self.data = data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def json(self, **kwargs):
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


class TestAPI(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.modules = patch.dict(sys.modules)
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.session = SimpleNamespace(request=Mock())
        self.api, self.client_error = load_api(self.session)
        self.client = self.api.OpenRouterAPI(object(), "test-key")

    async def test_successful_chat_sends_payload_and_returns_json(self):
        payload = {"model": "example", "messages": [{"role": "user", "content": "hello"}]}
        result = {"choices": [{"message": {"content": "hi"}}]}
        self.session.request.return_value = Response(200, result)
        self.assertEqual(await self.client.async_chat(payload), result)
        args, kwargs = self.session.request.call_args
        self.assertEqual(args, ("POST", "https://openrouter.ai/api/v1/chat/completions"))
        self.assertEqual(kwargs["json"], payload)
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer " + "test-key")

    async def test_transcription_and_model_discovery(self):
        payload = {"model": "example", "input_audio": {"data": "YWJj", "format": "wav"}, "language": "en"}
        self.session.request.return_value = Response(200, {"text": "hello", "usage": {"total_tokens": 1}})
        self.assertEqual((await self.client.async_transcribe(payload))["text"], "hello")
        args, kwargs = self.session.request.call_args
        self.assertEqual(args, ("POST", "https://openrouter.ai/api/v1/audio/transcriptions"))
        self.assertEqual(kwargs["json"], payload)
        self.session.request.return_value = Response(200, {"data": [{"id": "example"}]})
        self.assertEqual(await self.client.async_list_models("transcription"), [{"id": "example"}])
        self.assertEqual(self.session.request.call_args.kwargs["params"], {"output_modalities": "transcription"})

    async def test_transcription_errors(self):
        for status, data, error in (
            (401, {"error": {"message": "denied"}}, self.api.OpenRouterAuthError),
            (402, {"error": {"message": "budget"}}, self.api.OpenRouterAPIError),
            (200, {"error": {"message": "provider failed"}}, self.api.OpenRouterAPIError),
        ):
            with self.subTest(status=status):
                self.session.request.return_value = Response(status, data)
                with self.assertRaises(error) as caught:
                    await self.client.async_transcribe({})
                self.assertEqual(caught.exception.status, status)

    async def test_non_json_http_error(self):
        self.session.request.return_value = Response(502, ValueError("not JSON"))
        with self.assertRaises(self.api.OpenRouterAPIError) as caught:
            await self.client.async_validate_key()
        self.assertEqual(caught.exception.status, 502)
        self.assertIn("request failed", str(caught.exception))

    async def test_auth_errors(self):
        for status in (401, 403):
            with self.subTest(status=status):
                self.session.request.return_value = Response(status, {"error": {"message": "denied"}})
                with self.assertRaises(self.api.OpenRouterAuthError) as caught:
                    await self.client.async_validate_key()
                self.assertEqual(caught.exception.status, status)
                self.assertIn("denied", str(caught.exception))

    async def test_success_status_with_error_payload(self):
        self.session.request.return_value = Response(200, {"error": {"message": "provider failed"}})
        with self.assertRaises(self.api.OpenRouterAPIError) as caught:
            await self.client.async_chat({})
        self.assertEqual(caught.exception.status, 200)
        self.assertIn("provider failed", str(caught.exception))

    async def test_transport_and_timeout_errors(self):
        for error in (self.client_error("connection lost"), TimeoutError("timed out")):
            with self.subTest(error=error):
                self.session.request.side_effect = error
                with self.assertRaises(self.api.OpenRouterAPIError) as caught:
                    await self.client.async_chat({})
                self.assertIs(caught.exception.__cause__, error)
                self.assertIn("Cannot reach OpenRouter", str(caught.exception))
