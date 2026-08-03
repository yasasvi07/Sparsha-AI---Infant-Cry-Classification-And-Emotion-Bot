"""
Language detection and translation helpers for multilingual chat.
"""

from typing import Dict, Optional

try:
    from langdetect import DetectorFactory, LangDetectException, detect

    DetectorFactory.seed = 0
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

try:
    from deep_translator import GoogleTranslator

    TRANSLATOR_AVAILABLE = True
except ImportError:
    TRANSLATOR_AVAILABLE = False


LANGUAGE_OPTIONS = {
    "Auto-detect": "auto",
    "English": "en",
    "Assamese": "as",
    "Bengali": "bn",
    "Bodo": "brx",
    "Dogri": "doi",
    "Gujarati": "gu",
    "Hindi": "hi",
    "Kannada": "kn",
    "Kashmiri": "ks",
    "Konkani": "gom",
    "Maithili": "mai",
    "Malayalam": "ml",
    "Manipuri": "mni-Mtei",
    "Marathi": "mr",
    "Nepali": "ne",
    "Odia": "or",
    "Punjabi": "pa",
    "Sanskrit": "sa",
    "Santali": "sat",
    "Sindhi": "sd",
    "Tamil": "ta",
    "Telugu": "te",
    "Urdu": "ur",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Arabic": "ar",
}

LANGUAGE_NAMES = {code: name for name, code in LANGUAGE_OPTIONS.items()}


class LanguageSupport:
    """Detects user language and prepares text for English emotion models."""

    def detect_language(self, text: str) -> str:
        if not text or not text.strip() or not LANGDETECT_AVAILABLE:
            return "en"

        try:
            return detect(text)
        except LangDetectException:
            return "en"

    def language_name(self, language_code: Optional[str]) -> str:
        return LANGUAGE_NAMES.get(language_code or "en", language_code or "English")

    def translate_text(self, text: str, source_lang: str = "auto", target_lang: str = "en") -> str:
        if not text or source_lang == target_lang or not TRANSLATOR_AVAILABLE:
            return text

        try:
            return GoogleTranslator(source=source_lang, target=target_lang).translate(text)
        except Exception as exc:
            print(f"Translation unavailable ({source_lang} -> {target_lang}): {exc}")
            return text

    def prepare_message(self, text: str, language_override: str = "auto") -> Dict:
        source_lang = self.detect_language(text)
        response_lang = source_lang if language_override in (None, "auto") else language_override
        english_text = text if source_lang == "en" else self.translate_text(text, source_lang, "en")

        return {
            "original_text": text,
            "english_text": english_text,
            "source_lang": source_lang,
            "source_language_name": self.language_name(source_lang),
            "response_lang": response_lang,
            "response_language_name": self.language_name(response_lang),
            "translation_used": english_text != text,
        }
