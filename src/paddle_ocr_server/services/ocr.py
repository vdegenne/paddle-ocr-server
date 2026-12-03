from paddleocr import PaddleOCR

from .cache import cache

PPOCRV6_LANGUAGES = {
    "ch",
    "chinese_cht",
    "en",
    "japan",
    "af",
    "az",
    "bs",
    "ca",
    "cs",
    "cy",
    "da",
    "de",
    "es",
    "et",
    "eu",
    "fi",
    "fr",
    "ga",
    "gl",
    "hr",
    "hu",
    "id",
    "is",
    "it",
    "ku",
    "la",
    "lb",
    "lt",
    "mi",
    "ms",
    "mt",
    "nl",
    "no",
    "oc",
    "pl",
    "pt",
    "qu",
    "rm",
    "ro",
    "rs_latin",
    "sk",
    "sl",
    "sq",
    "sv",
    "sw",
    "tl",
    "tr",
    "uz",
    "vi",
    "french",
    "german",
}

LANGUAGE_TO_ENGINE = {
    **dict.fromkeys(PPOCRV6_LANGUAGES, "ppocrv6"),
    "korean": "korean",
    "el": "greek",
}

ENGINE_CONFIGS = {
    "ppocrv6": {},
    "korean": {"lang": "korean"},
    "greek": {"lang": "el"},
}

_engines = {}


def get_engine(language):
    engine_name = LANGUAGE_TO_ENGINE.get(language)

    if engine_name is None:
        raise ValueError(f"Unsupported language: {language}")

    if engine_name not in _engines:
        _engines[engine_name] = PaddleOCR(**ENGINE_CONFIGS[engine_name])

    return engine_name, _engines[engine_name]


def predict(image, image_bytes, language="japan"):
    engine_name, engine = get_engine(language)

    cache_key = cache.make_key(image_bytes, engine_name)
    cached_result = cache.get(cache_key)

    if cached_result is not None:
        return cached_result

    results = [result.json for result in engine.predict(image)]

    cache.set(cache_key, results)

    return results
