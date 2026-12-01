"""Tests for shared request serialization without Home Assistant."""
import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_chat_responses import load_platforms


class TestEntitySerialization(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.modules = patch.dict(sys.modules)
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.entity, self.conversation, _, self.error = load_platforms()

        async def run_job(job):
            return job()

        self.hass = SimpleNamespace(async_add_executor_job=run_job)

    async def test_messages_include_system_user_assistant_and_tool_result(self):
        conversation = self.conversation.conversation
        call = SimpleNamespace(id="call-1", tool_name="turn_on", tool_args={"entity_id": "light.test"})
        assistant = conversation.AssistantContent(content="Working", tool_calls=[call])
        result = conversation.ToolResultContent(
            tool_call_id="call-1", result=SimpleNamespace(data={"success": True}, error=None),
        )
        log = SimpleNamespace(content=[
            SimpleNamespace(role="system", content="Be helpful"),
            SimpleNamespace(role="user", content="Turn on the light"),
            assistant, result,
        ])
        messages = await self.entity.async_messages(self.hass, log)
        self.assertEqual(messages[:2], [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Turn on the light"},
        ])
        self.assertEqual(messages[2]["role"], "assistant")
        self.assertEqual(messages[2]["content"], "Working")
        serialized = messages[2]["tool_calls"][0]
        self.assertEqual((serialized["id"], serialized["type"], serialized["function"]["name"]), ("call-1", "function", "turn_on"))
        self.assertEqual(json.loads(serialized["function"]["arguments"]), {"entity_id": "light.test"})
        self.assertEqual(messages[3]["role"], "tool")
        self.assertEqual(messages[3]["tool_call_id"], "call-1")
        self.assertEqual(json.loads(messages[3]["content"]), {"data": {"success": True}, "error": None})

    async def test_user_image_is_encoded_as_data_url(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(b"image bytes")
            user = self.conversation.conversation.UserContent()
            user.role, user.content = "user", "Describe this"
            user.attachments = [SimpleNamespace(path=path, mime_type="image/png")]
            messages = await self.entity.async_messages(self.hass, SimpleNamespace(content=[user]))
        self.assertEqual(messages, [{
            "role": "user", "content": [
                {"type": "text", "text": "Describe this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2UgYnl0ZXM="}},
            ],
        }])

    async def test_image_mime_and_missing_file_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(b"image")
            with self.assertRaisesRegex(self.error, "Only image attachments"):
                await self.entity._async_image_part(self.hass, path, "text/plain")
            with self.assertRaisesRegex(self.error, "missing or exceeds 10 MB"):
                await self.entity._async_image_part(self.hass, path.with_name("missing.png"), "image/png")

    async def test_attachment_size_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            with path.open("wb") as file:
                file.truncate(10 * 1024 * 1024)
            part = await self.entity._async_image_part(self.hass, path, "image/png")
            prefix = "data:image/png;base64,"
            self.assertTrue(part["image_url"]["url"].startswith(prefix))
            self.assertEqual(len(base64.b64decode(part["image_url"]["url"][len(prefix):])), 10 * 1024 * 1024)
            with path.open("ab") as file:
                file.write(b"x")
            with (
                patch.object(Path, "read_bytes", side_effect=AssertionError("oversized file read")),
                self.assertRaisesRegex(self.error, "missing or exceeds 10 MB"),
            ):
                await self.entity._async_image_part(self.hass, path, "image/png")

    def test_tool_schema_formatting(self):
        schema = {
            "type": "object", "properties": {"value": {"type": "string", "anyOf": [{"type": "string"}]}},
            "required": ["value"], "oneOf": [], "anyOf": [], "allOf": [],
        }
        serializer = object()
        parameters = object()
        convert = Mock(return_value=schema)
        self.entity.probatio.to_openapi = convert
        tool = SimpleNamespace(name="set_value", description="Set a value", parameters=parameters)
        formatted = self.entity._format_tool(tool, serializer)
        convert.assert_called_once_with(parameters, custom_serializer=serializer, openapi_version="3.1.0")
        self.assertEqual(formatted, {"type": "function", "function": {
            "name": "set_value", "description": "Set a value",
            "parameters": {
                "type": "object", "properties": {"value": {"type": "string", "anyOf": [{"type": "string"}]}},
                "required": ["value"],
            },
        }})
        tool.description = None
        self.assertNotIn("description", self.entity._format_tool(tool, serializer)["function"])
