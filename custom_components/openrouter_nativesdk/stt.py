"""Speech-to-text platform."""
from __future__ import annotations

import base64
import logging
from collections.abc import AsyncIterable

from homeassistant.components import stt
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .api import OpenRouterAPIError
from .audio import pcm_to_wav
from .entity import OpenRouterLLMEntity

_LOGGER = logging.getLogger(__name__)
MAX_AUDIO_BYTES = 10 * 1024 * 1024
SUPPORTED_LANGUAGES = [
    "af", "ar", "az", "be", "bg", "bn", "bs", "ca", "cs", "cy", "da", "de",
    "el", "en", "es", "et", "fa", "fi", "fr", "gl", "gu", "he", "hi", "hr",
    "hu", "hy", "id", "is", "it", "ja", "kk", "kn", "ko", "lt", "lv", "mi",
    "mk", "ml", "mr", "ms", "nb", "ne", "nl", "no", "pl", "pt", "ro", "ru",
    "sk", "sl", "sr", "sv", "sw", "ta", "te", "th", "tr", "uk", "ur", "vi", "zh",
]


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddConfigEntryEntitiesCallback) -> None:
    for subentry in entry.subentries.values():
        if subentry.subentry_type == "stt":
            async_add_entities([OpenRouterSTTEntity(entry, subentry)], config_subentry_id=subentry.subentry_id)


class OpenRouterSTTEntity(OpenRouterLLMEntity, stt.SpeechToTextEntity):
    """OpenRouter speech transcription entity."""

    _attr_has_entity_name = False

    def __init__(self, entry: ConfigEntry, subentry: ConfigSubentry) -> None:
        super().__init__(entry, subentry)
        self._attr_name = subentry.title

    @property
    def supported_languages(self) -> list[str]:
        return SUPPORTED_LANGUAGES

    @property
    def supported_formats(self) -> list[stt.AudioFormats]:
        return [stt.AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[stt.AudioCodecs]:
        return [stt.AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[stt.AudioBitRates]:
        return [stt.AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[stt.AudioSampleRates]:
        return [stt.AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[stt.AudioChannels]:
        return [stt.AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]) -> stt.SpeechResult:
        if not self.check_metadata(metadata):
            _LOGGER.error("Unsupported OpenRouter transcription audio metadata")
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        audio = bytearray()
        async for chunk in stream:
            if len(audio) + len(chunk) > MAX_AUDIO_BYTES:
                _LOGGER.error("OpenRouter transcription audio exceeds the 10 MB limit")
                return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
            audio.extend(chunk)
        if not audio or len(audio) % 2:
            _LOGGER.error("OpenRouter transcription audio is empty or incomplete")
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        model = self.subentry.data[CONF_MODEL]
        language = metadata.language.split("-")[0].lower()
        if language == "nb" and model.startswith("openai/whisper"):
            language = "no"
        payload = {
            "model": model,
            "input_audio": {
                "data": base64.b64encode(pcm_to_wav(bytes(audio), metadata.sample_rate.value, metadata.channel.value)).decode("ascii"),
                "format": "wav",
            },
            "language": language,
        }
        try:
            response = await self._async_call(self.client.async_transcribe, payload)
        except OpenRouterAPIError as err:
            _LOGGER.error("OpenRouter transcription request failed: %s", err)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        text = response.get("text")
        if not isinstance(text, str) or not text.strip():
            _LOGGER.error("OpenRouter returned no transcription")
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        return stt.SpeechResult(text, stt.SpeechResultState.SUCCESS)
