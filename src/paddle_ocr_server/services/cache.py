from collections import OrderedDict
from hashlib import sha256
from typing import Any


class OCRCache:
    def __init__(self, max_size=50):
        self.max_size = max_size
        self._cache: OrderedDict[str, Any] = OrderedDict()

    def make_key(self, image_bytes: bytes, engine_name: str) -> str:
        image_hash = sha256(image_bytes).hexdigest()
        return f"{engine_name}:{image_hash}"

    def get(self, key: str):
        if key not in self._cache:
            return None

        self._cache.move_to_end(key)
        return self._cache[key]

    def set(self, key: str, value: Any):
        self._cache[key] = value
        self._cache.move_to_end(key)

        if len(self._cache) > self.max_size:
            self._cache.popitem(last=False)


cache = OCRCache(max_size=50)
