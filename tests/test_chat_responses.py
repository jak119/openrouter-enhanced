"""Tests for chat response validation without Home Assistant."""
import importlib.util
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, patch


def load_platforms():
    def module(name, **attributes):
        stub = ModuleType(name)
        stub.__dict__.update(attributes)
        sys.modules[name] = stub
        return stub

    def load(name):
        path = Path(__file__).parent.parent / "custom_components" / "openrouter_nativesdk" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"_test_openrouter.{name}", path)
        result = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = result
        spec.loader.exec_module(result)
        return result

    class HomeAssistantError(Exception):
        pass

    class OpenRouterAPIError(Exception):
        pass

    class AssistantContent:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class ToolResultContent:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    module("probatio")
    module("homeassistant")
    module("homeassistant.components")
    module(
        "homeassistant.components.conversation",
        ConversationEntity=type("ConversationEntity", (), {}),
        ConverseError=type("ConverseError", (Exception,), {}),
        AssistantContent=AssistantContent,
        ToolResultContent=ToolResultContent,
        UserContent=type("UserContent", (), {}),
    )
    module(
        "homeassistant.components.ai_task",
        AITaskEntity=type("AITaskEntity", (), {}),
        AITaskEntityFeature=SimpleNamespace(GENERATE_DATA=1, SUPPORT_ATTACHMENTS=2),
    )
    module("homeassistant.config_entries", ConfigEntry=object, ConfigSubentry=object)
    module("homeassistant.const", CONF_MODEL="model", CONF_LLM_HASS_API="llm", CONF_PROMPT="prompt", MATCH_ALL="*")
    module("homeassistant.core", HomeAssistant=object)
    module("homeassistant.exceptions", HomeAssistantError=HomeAssistantError)
    module("homeassistant.helpers")
    module("homeassistant.helpers.device_registry")
    module("homeassistant.helpers.issue_registry")
    module("homeassistant.helpers.llm", ToolInput=lambda **kwargs: SimpleNamespace(**kwargs))
    module("homeassistant.helpers.entity", Entity=type("Entity", (), {}))
    module("homeassistant.helpers.entity_platform", AddConfigEntryEntitiesCallback=object)
    module("homeassistant.helpers.json", json_dumps=json.dumps)
    module("homeassistant.util", slugify=lambda value: value)
    module("homeassistant.util.json", json_loads=json.loads)
    module("_test_openrouter")
    module("_test_openrouter.api", OpenRouterAPI=object, OpenRouterAPIError=OpenRouterAPIError)
    module(
        "_test_openrouter.const",
        CONF_ALLOWED_MODELS="allowed", CONF_COST_TIER="cost", CONF_EXCLUDED_MODELS="excluded",
        CONF_WEB_SEARCH="web", DOMAIN="openrouter_nativesdk",
    )
    module("_test_openrouter.issues", async_check_key=None, budget_issue_id=None)
    module("_test_openrouter.routing", build_plugins=None, build_tools=None)
    entity = load("entity")
    return entity, load("conversation"), load("ai_task"), HomeAssistantError


class TestChatResponses(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.modules = patch.dict(sys.modules)
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.shared, self.platform, self.ai_task, self.error = load_platforms()

    def test_choice_and_message_shapes(self):
        for choices in (None, {}, "private", [], [None], [1], [{}], [{"message": None}], [{"message": []}]):
            with self.subTest(choices=choices), self.assertRaisesRegex(self.error, "^OpenRouter returned no choices$"):
                self.shared.response_message({"choices": choices})
        message = {"content": "hello"}
        self.assertIs(self.shared.response_message({"choices": [{"message": message}]}), message)

    def test_invalid_tool_calls(self):
        valid = {"id": "call-id", "function": {"name": "turn_on", "arguments": "{}"}}
        invalid = (
            "private", {}, [None], [1], [{}], [{"function": valid["function"]}],
            [{"id": "", "function": valid["function"]}], [{"id": " ", "function": valid["function"]}],
            [{"id": 1, "function": valid["function"]}], [{"id": "id", "function": None}],
            [{"id": "id", "function": {}}], [{"id": "id", "function": {"name": " ", "arguments": "{}"}}],
        )
        for calls in invalid:
            with self.subTest(calls=calls), self.assertRaisesRegex(self.error, "^OpenRouter returned invalid tool calls$"):
                self.platform._assistant_content({"tool_calls": calls}, "agent")

    def test_invalid_tool_arguments(self):
        for arguments in (None, "", "private", "[]", "null", '"string"', "42", {}, []):
            call = {"id": "id", "function": {"name": "tool", "arguments": arguments}}
            with self.subTest(arguments=arguments), self.assertRaisesRegex(self.error, "^OpenRouter returned invalid tool arguments$"):
                self.platform._assistant_content({"tool_calls": [call]}, "agent")

    async def test_valid_tool_round(self):
        entity = self.platform.OpenRouterConversationEntity.__new__(self.platform.OpenRouterConversationEntity)
        entity.entity_id = "conversation.test"
        entity.hass = object()
        entity._async_build_payload = AsyncMock(return_value={"messages": []})
        call = {"id": "call-id", "type": "function", "function": {"name": "turn_on", "arguments": '{"entity_id":"light.test"}'}}
        entity._async_chat = AsyncMock(side_effect=[
            {"choices": [{"message": {"content": None, "tool_calls": [call]}}]},
            {"choices": [{"message": {"content": "Done"}}]},
        ])

        class ChatLog:
            unresponded_tool_results = False

            def __init__(self):
                self.content = []

            async def async_add_assistant_content(self, assistant):
                self.content.append(assistant)
                self.unresponded_tool_results = bool(assistant.tool_calls)
                if assistant.tool_calls:
                    tool = assistant.tool_calls[0]
                    self.content.append(self_result(tool))
                yield None

        def self_result(tool):
            return self.platform.conversation.ToolResultContent(
                tool_call_id=tool.id, result=SimpleNamespace(data={"success": True}, error=None),
            )

        chat_log = ChatLog()
        await entity._async_handle_chat_log(chat_log)
        self.assertEqual(entity._async_chat.await_count, 2)
        tool = chat_log.content[0].tool_calls[0]
        self.assertEqual((tool.id, tool.tool_name, tool.tool_args), ("call-id", "turn_on", {"entity_id": "light.test"}))
        messages = entity._async_chat.await_args_list[1].args[0]["messages"]
        serialized = messages[0]["tool_calls"][0]
        self.assertEqual((serialized["id"], serialized["type"], serialized["function"]["name"]), ("call-id", "function", "turn_on"))
        self.assertEqual(json.loads(serialized["function"]["arguments"]), {"entity_id": "light.test"})
        self.assertEqual(messages[1]["tool_call_id"], "call-id")
        self.assertEqual(chat_log.content[-1].content, "Done")

    async def test_multiple_tool_rounds_send_previous_results(self):
        entity = self.platform.OpenRouterConversationEntity.__new__(self.platform.OpenRouterConversationEntity)
        entity.entity_id = "conversation.test"
        entity.hass = object()
        entity._async_build_payload = AsyncMock(return_value={"messages": []})
        requests = []

        async def chat(payload):
            requests.append(deepcopy(payload))
            number = len(requests)
            if number <= 2:
                call = {"id": f"call-{number}", "type": "function", "function": {
                    "name": "lookup", "arguments": json.dumps({"number": number}),
                }}
                return {"choices": [{"message": {"tool_calls": [call]}}]}
            return {"choices": [{"message": {"content": "Finished"}}]}

        entity._async_chat = AsyncMock(side_effect=chat)

        class ChatLog:
            unresponded_tool_results = False

            def __init__(self):
                self.content = []

            async def async_add_assistant_content(self, assistant):
                self.content.append(assistant)
                self.unresponded_tool_results = bool(assistant.tool_calls)
                if assistant.tool_calls:
                    self.content.append(self_result(assistant.tool_calls[0]))
                yield None

        def self_result(tool):
            return self.platform.conversation.ToolResultContent(
                tool_call_id=tool.id, result=SimpleNamespace(data={"number": tool.tool_args["number"]}, error=None),
            )

        log = ChatLog()
        await entity._async_handle_chat_log(log)
        self.assertEqual(len(requests), 3)
        self.assertEqual([message["role"] for message in requests[2]["messages"]], ["assistant", "tool", "assistant", "tool"])
        self.assertEqual([message["tool_call_id"] for message in requests[2]["messages"] if message["role"] == "tool"], ["call-1", "call-2"])
        self.assertEqual(json.loads(requests[2]["messages"][-1]["content"])["data"], {"number": 2})
        self.assertEqual(log.content[-1].content, "Finished")

    async def test_tool_iteration_cap_stops_repeated_calls(self):
        entity = self.platform.OpenRouterConversationEntity.__new__(self.platform.OpenRouterConversationEntity)
        entity.entity_id = "conversation.test"
        entity.hass = object()
        entity._async_build_payload = AsyncMock(return_value={"messages": []})
        call = {"id": "call-id", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        entity._async_chat = AsyncMock(return_value={"choices": [{"message": {"tool_calls": [call]}}]})

        class ChatLog:
            def __init__(self):
                self.content = []
                self.unresponded_tool_results = False

            async def async_add_assistant_content(self, assistant):
                self.content.append(assistant)
                self.content.append(self_result(assistant.tool_calls[0]))
                self.unresponded_tool_results = True
                yield None

        def self_result(tool):
            return self.platform.conversation.ToolResultContent(
                tool_call_id=tool.id, result=SimpleNamespace(data={}, error=None),
            )

        with self.assertRaisesRegex(self.error, "did not finish tool execution"):
            await entity._async_handle_chat_log(ChatLog())
        self.assertEqual(entity._async_chat.await_count, 10)

    async def test_callers_convert_or_propagate_validation_errors(self):
        chat_log = SimpleNamespace(async_provide_llm_data=AsyncMock(), llm_api=None, conversation_id="id")
        user_input = SimpleNamespace(as_llm_context=lambda domain: None, extra_system_prompt=None)
        entity = self.platform.OpenRouterConversationEntity.__new__(self.platform.OpenRouterConversationEntity)
        entity.subentry = SimpleNamespace(data={})
        entity._async_build_payload = AsyncMock(return_value={"messages": []})
        entity._async_chat = AsyncMock(return_value={"choices": [None]})
        with self.assertRaisesRegex(self.error, "^OpenRouter request failed: OpenRouter returned no choices$"):
            await entity._async_handle_message(user_input, chat_log)

        task_entity = self.ai_task.OpenRouterAITaskEntity.__new__(self.ai_task.OpenRouterAITaskEntity)
        task_entity._async_build_payload = AsyncMock(return_value={"messages": []})
        task_entity._async_chat = AsyncMock(return_value={"choices": [None]})
        with self.assertLogs(self.ai_task._LOGGER, level="ERROR") as logs, self.assertRaisesRegex(self.error, "^OpenRouter returned no choices$"):
            await task_entity._async_generate_data(SimpleNamespace(structure=None), chat_log)
        self.assertIn("OpenRouter returned no choices", logs.output[0])
