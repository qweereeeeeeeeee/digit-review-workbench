"""Stable failure codes and structured, credential-free diagnostic events."""
import json


class InferenceError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def event(logger, name, **fields):
    logger.warning(json.dumps({'event': name, **fields}, ensure_ascii=False))
