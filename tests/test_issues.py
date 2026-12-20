"""Tests for key health repair issues without Home Assistant."""
import importlib.util
import sys
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch


def load_issues(now):
    def module(name, **attributes):
        stub = ModuleType(name)
        stub.__dict__.update(attributes)
        sys.modules[name] = stub
        return stub

    class APIError(Exception):
        pass

    class AuthError(APIError):
        pass

    registry = module(
        "homeassistant.helpers.issue_registry",
        IssueSeverity=SimpleNamespace(WARNING="warning", ERROR="error"),
        async_create_issue=Mock(), async_delete_issue=Mock(),
    )
    module("homeassistant")
    module("homeassistant.config_entries", ConfigEntry=object)
    module("homeassistant.core", HomeAssistant=object, callback=lambda fn: fn)
    module("homeassistant.helpers")
    module("homeassistant.util")
    module("homeassistant.util.dt", parse_datetime=datetime.fromisoformat, utcnow=lambda: now, as_local=lambda value: value)
    module("_test_openrouter")
    module("_test_openrouter.api", OpenRouterAPIError=APIError, OpenRouterAuthError=AuthError)
    module("_test_openrouter.const", DOMAIN="openrouter_nativesdk", KEYS_URL="https://example.com/keys")
    path = Path(__file__).parent.parent / "custom_components" / "openrouter_nativesdk" / "issues.py"
    spec = importlib.util.spec_from_file_location("_test_openrouter.issues", path)
    issues = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(issues)
    return issues, registry, APIError, AuthError


class TestIssues(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.modules = patch.dict(sys.modules)
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.now = datetime(2026, 1, 1, tzinfo=UTC)
        self.issues, self.registry, self.api_error, self.auth_error = load_issues(self.now)
        self.hass = object()
        self.entry = SimpleNamespace(
            entry_id="entry", title="Account", async_start_reauth=Mock(),
            runtime_data=SimpleNamespace(async_validate_key=AsyncMock()),
        )

    async def test_expiry_warning(self):
        expires = self.now + timedelta(days=7)
        self.entry.runtime_data.async_validate_key.return_value = {"label": "My key", "expires_at": expires.isoformat()}
        await self.issues.async_check_key(self.hass, self.entry)
        args, kwargs = self.registry.async_create_issue.call_args
        self.assertEqual(args, (self.hass, "openrouter_nativesdk", "key_expiring_entry"))
        self.assertEqual(kwargs["severity"], "warning")
        self.assertTrue(kwargs["is_fixable"])
        self.assertEqual(kwargs["translation_placeholders"]["label"], "My key")
        self.assertEqual(kwargs["translation_placeholders"]["expires_at"], "2026-01-08 00:00")
        self.entry.async_start_reauth.assert_not_called()

    async def test_expired_key_starts_reauth(self):
        self.entry.runtime_data.async_validate_key.return_value = {"expires_at": self.now.isoformat()}
        await self.issues.async_check_key(self.hass, self.entry)
        self.entry.async_start_reauth.assert_called_once_with(self.hass)
        self.registry.async_delete_issue.assert_any_call(self.hass, "openrouter_nativesdk", "key_expiring_entry")
        self.registry.async_create_issue.assert_not_called()

    async def test_budget_exhaustion_from_either_limit(self):
        for info in (
            {"limit": 1, "limit_remaining": 0},
            {"limit": None, "effective_budget": {"remaining_usd": -0.01}},
            {"limit_remaining": 0},
        ):
            with self.subTest(info=info):
                self.registry.async_create_issue.reset_mock()
                self.issues.async_update_issues(self.hass, self.entry, info)
                args, kwargs = self.registry.async_create_issue.call_args
                self.assertEqual(args, (self.hass, "openrouter_nativesdk", "budget_exhausted_entry"))
                self.assertEqual(kwargs["severity"], "error")
                self.assertFalse(kwargs["is_fixable"])
                self.assertEqual(kwargs["translation_placeholders"]["label"], "Account")

    async def test_zero_limit_clears_budget_issue(self):
        for limit in (0, 0.0):
            with self.subTest(limit=limit):
                self.registry.async_create_issue.reset_mock()
                self.registry.async_delete_issue.reset_mock()
                self.entry.runtime_data.async_validate_key.return_value = {
                    "limit": limit,
                    "limit_remaining": 0,
                    "effective_budget": {"remaining_usd": -0.01},
                }
                await self.issues.async_check_key(self.hass, self.entry)
                self.registry.async_delete_issue.assert_any_call(
                    self.hass, "openrouter_nativesdk", "budget_exhausted_entry"
                )
                self.registry.async_create_issue.assert_not_called()

    async def test_healthy_key_clears_issues(self):
        self.entry.runtime_data.async_validate_key.return_value = {
            "expires_at": (self.now + timedelta(days=8)).isoformat(),
            "limit_remaining": 1, "effective_budget": {"remaining_usd": 1},
        }
        await self.issues.async_check_key(self.hass, self.entry)
        self.registry.async_delete_issue.assert_any_call(self.hass, "openrouter_nativesdk", "key_expiring_entry")
        self.registry.async_delete_issue.assert_any_call(self.hass, "openrouter_nativesdk", "budget_exhausted_entry")
        self.registry.async_create_issue.assert_not_called()
        self.entry.async_start_reauth.assert_not_called()

    async def test_rejected_key_clears_issues_and_starts_reauth(self):
        self.entry.runtime_data.async_validate_key.side_effect = self.auth_error()
        await self.issues.async_check_key(self.hass, self.entry)
        self.assertEqual(self.registry.async_delete_issue.call_count, 2)
        self.entry.async_start_reauth.assert_called_once_with(self.hass)

    async def test_transient_api_error_preserves_issues(self):
        self.entry.runtime_data.async_validate_key.side_effect = self.api_error()
        await self.issues.async_check_key(self.hass, self.entry)
        self.registry.async_create_issue.assert_not_called()
        self.registry.async_delete_issue.assert_not_called()
        self.entry.async_start_reauth.assert_not_called()
