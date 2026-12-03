import time
import cv2
from paddleocr import PaddleOCR

from .cache import cache

PPOCRV6_SMALL_LANGUAGES = {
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

PPOCRV6_DEFAULT_LANGUAGES = {
    "ch",
    "chinese_cht",
}

LANGUAGE_TO_ENGINE = {
    **dict.fromkeys(PPOCRV6_SMALL_LANGUAGES, "ppocrv6_small"),
    **dict.fromkeys(PPOCRV6_DEFAULT_LANGUAGES, "ppocrv6_default"),
    "korean": "korean",
    "el": "greek",
}

ENGINE_CONFIGS = {
    "ppocrv6_small": {
        "text_detection_model_name": "PP-OCRv6_small_det",
        "text_recognition_model_name": "PP-OCRv6_small_rec",
    },
    "ppocrv6_default": {},
    "korean": {"lang": "korean"},
    "greek": {"lang": "el"},
}

_engines = {}


def get_engine(language):
    engine_name = LANGUAGE_TO_ENGINE.get(language)

    if engine_name is None:
        raise ValueError(f"Unsupported language: {language}")

    if engine_name not in _engines:
        _engines[engine_name] = PaddleOCR(
            text_det_unclip_ratio=2.5,
            engine="onnxruntime",
            **ENGINE_CONFIGS[engine_name],
        )

    return engine_name, _engines[engine_name]


def predict(image, image_bytes, language="japan"):
    engine_name, engine = get_engine(language)

    cache_key = cache.make_key(image_bytes, engine_name)
    cached_result = cache.get(cache_key)

    if cached_result is not None:
        return cached_result

    padding = 32

    start = time.perf_counter()

    padded_image = cv2.copyMakeBorder(
        image,
        0,
        0,
        padding,
        padding,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )

    padding_time = time.perf_counter() - start

    start = time.perf_counter()

    raw_results = engine.predict(padded_image)

    ocr_time = time.perf_counter() - start

    print(f"Image padding: {padding_time * 1000:.2f} ms")
    print(f"OCR inference: {ocr_time * 1000:.2f} ms")

    for result in raw_results:
        print("POLYS:", result.json["res"]["dt_polys"])
        print("DET PARAMS:", result.json["res"]["text_det_params"])
        print("TEXT:", result.json["res"]["rec_texts"])
        print("BOXES:", result.json["res"]["rec_boxes"])

    results = [result.json for result in raw_results]

    cache.set(cache_key, results)

    return results
