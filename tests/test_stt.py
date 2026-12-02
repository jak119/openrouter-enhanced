"""Tests for the speech-to-text entity without Home Assistant."""
import base64
import importlib.util
import io
import sys
import unittest
import wave
from enum import Enum, IntEnum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch


def load_stt():
    def module(name, **attributes):
        stub = ModuleType(name)
        stub.__dict__.update(attributes)
        sys.modules[name] = stub
        return stub

    class Formats(Enum):
        WAV = "wav"
        OGG = "ogg"

    class Codecs(Enum):
        PCM = "pcm"
        OPUS = "opus"

    class Bits(IntEnum):
        BITRATE_16 = 16

    class Rates(IntEnum):
        SAMPLERATE_16000 = 16000

    class Channels(IntEnum):
        CHANNEL_MONO = 1

    class State(Enum):
        SUCCESS = "success"
        ERROR = "error"

    class STTEntity:
        def check_metadata(self, metadata):
            return all((
                metadata.language in self.supported_languages,
                metadata.format in self.supported_formats,
                metadata.codec in self.supported_codecs,
                metadata.bit_rate in self.supported_bit_rates,
                metadata.sample_rate in self.supported_sample_rates,
                metadata.channel in self.supported_channels,
            ))

    class Entity:
        def __init__(self, entry, subentry):
            self.entry = entry
            self.subentry = subentry
            self.client = entry.runtime_data
            self._attr_unique_id = subentry.subentry_id

        async def _async_call(self, request, payload):
            return await request(payload)

    class APIError(Exception):
        pass

    module("homeassistant")
    module("homeassistant.components")
    module(
        "homeassistant.components.stt", SpeechToTextEntity=STTEntity,
        AudioFormats=Formats, AudioCodecs=Codecs, AudioBitRates=Bits,
        AudioSampleRates=Rates, AudioChannels=Channels, SpeechResultState=State,
        SpeechResult=lambda text, result: SimpleNamespace(text=text, result=result),
    )
    module("homeassistant.config_entries", ConfigEntry=object, ConfigSubentry=object)
    module("homeassistant.const", CONF_MODEL="model")
    module("homeassistant.core", HomeAssistant=object)
    module("homeassistant.helpers")
    module("homeassistant.helpers.entity_platform", AddConfigEntryEntitiesCallback=object)
    module("_test_openrouter")
    module("_test_openrouter.api", OpenRouterAPIError=APIError)
    module("_test_openrouter.entity", OpenRouterLLMEntity=Entity)
    root = Path(__file__).parent.parent / "custom_components" / "openrouter_nativesdk"
    for name in ("audio", "stt"):
        spec = importlib.util.spec_from_file_location(f"_test_openrouter.{name}", root / f"{name}.py")
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
        sys.modules[spec.name] = loaded
    return loaded, APIError


async def chunks(*parts):
    for part in parts:
        yield part


class TestSTT(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        modules = patch.dict(sys.modules)
        modules.start()
        self.addCleanup(modules.stop)
        self.platform, self.api_error = load_stt()
        self.stt = sys.modules["homeassistant.components.stt"]
        self.client = SimpleNamespace(async_transcribe=AsyncMock(return_value={"text": "turn on the light"}))
        self.subentry = SimpleNamespace(title="Transcriber", subentry_id="id", subentry_type="stt", data={"model": "test/model"})
        self.entry = SimpleNamespace(runtime_data=self.client, subentries={"id": self.subentry})
        self.entity = self.platform.OpenRouterSTTEntity(self.entry, self.subentry)
        self.metadata = SimpleNamespace(
            language="en", format=self.stt.AudioFormats.WAV, codec=self.stt.AudioCodecs.PCM,
            bit_rate=self.stt.AudioBitRates.BITRATE_16, sample_rate=self.stt.AudioSampleRates.SAMPLERATE_16000,
            channel=self.stt.AudioChannels.CHANNEL_MONO,
        )

    async def test_setup_and_transcription(self):
        add_entities = Mock()
        self.entry.subentries["other"] = SimpleNamespace(subentry_type="tts")
        await self.platform.async_setup_entry(None, self.entry, add_entities)
        self.assertEqual(add_entities.call_args.kwargs["config_subentry_id"], "id")
        self.assertEqual(len(add_entities.call_args.args[0]), 1)
        self.assertEqual(self.entity._attr_name, "Transcriber")
        self.assertEqual(self.entity._attr_unique_id, "id")
        result = await self.entity.async_process_audio_stream(self.metadata, chunks(b"\x01", b"\x02\x03\x04"))
        self.assertEqual((result.text, result.result), ("turn on the light", self.stt.SpeechResultState.SUCCESS))
        payload = self.client.async_transcribe.call_args.args[0]
        self.assertEqual(payload["model"], "test/model")
        self.assertEqual(payload["language"], "en")
        self.assertEqual(payload["input_audio"]["format"], "wav")
        with wave.open(io.BytesIO(base64.b64decode(payload["input_audio"]["data"]))) as audio:
            self.assertEqual((audio.getframerate(), audio.getsampwidth(), audio.getnchannels()), (16000, 2, 1))
            self.assertEqual(audio.readframes(audio.getnframes()), b"\x01\x02\x03\x04")

    async def test_invalid_audio_and_metadata(self):
        for parts in ((), (b"\x00",), (b"\x00" * (self.platform.MAX_AUDIO_BYTES + 1),)):
            with self.subTest(length=sum(map(len, parts))):
                result = await self.entity.async_process_audio_stream(self.metadata, chunks(*parts))
                self.assertEqual(result.result, self.stt.SpeechResultState.ERROR)
        self.metadata.codec = self.stt.AudioCodecs.OPUS
        result = await self.entity.async_process_audio_stream(self.metadata, chunks(b"\x00\x00"))
        self.assertEqual(result.result, self.stt.SpeechResultState.ERROR)
        self.client.async_transcribe.assert_not_awaited()

    async def test_norwegian_language_for_whisper_and_other_models(self):
        self.metadata.language = "nb"
        for model, expected in (("openai/whisper-large-v3", "no"), ("other/model", "nb")):
            with self.subTest(model=model):
                self.subentry.data["model"] = model
                result = await self.entity.async_process_audio_stream(self.metadata, chunks(b"\x00\x00"))
                self.assertEqual(result.result, self.stt.SpeechResultState.SUCCESS)
                self.assertEqual(self.client.async_transcribe.call_args.args[0]["language"], expected)

    async def test_transcription_failures(self):
        for response in ({}, {"text": None}, {"text": ""}, {"text": 12}):
            with self.subTest(response=response):
                self.client.async_transcribe.return_value = response
                result = await self.entity.async_process_audio_stream(self.metadata, chunks(b"\x00\x00"))
                self.assertEqual(result.result, self.stt.SpeechResultState.ERROR)
        self.client.async_transcribe.side_effect = self.api_error("provider failed")
        result = await self.entity.async_process_audio_stream(self.metadata, chunks(b"\x00\x00"))
        self.assertEqual((result.text, result.result), (None, self.stt.SpeechResultState.ERROR))
