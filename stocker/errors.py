"""Errors the interface knows how to explain.

Every failure carries a ``code`` (a key in the language files) and the values
its sentence needs. Nothing in Stocker may turn a failure into a number.
"""
from __future__ import annotations


class StockerError(Exception):
    status = 500

    def __init__(self, code: str, detail: str = "", **params):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail
        self.params = params

    def as_dict(self) -> dict:
        return {"code": self.code, "params": self.params, "detail": self.detail}


class SourceError(StockerError):
    """A data source could not be reached or answered with an error."""

    status = 502


class NotFound(StockerError):
    status = 404


class BadInput(StockerError):
    status = 400
