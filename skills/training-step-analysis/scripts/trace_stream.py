"""Stream a Chrome trace at event boundaries, validating the enclosing JSON too."""

import json
from decimal import Decimal


def invalid_number(value):
    raise ValueError(f"Invalid JSON number {value}")


class Reader:
    """Keep one JSON value plus a bounded lookahead, not the entire trace."""

    def __init__(self, stream, chunk_size=262144, max_item=32 * 1024 * 1024):
        self.stream = stream
        self.chunk_size = chunk_size
        self.max_item = max_item
        self.data = ""
        self.pos = 0
        self.eof = False
        self.decoder = json.JSONDecoder(parse_float=Decimal, parse_constant=invalid_number)

    def refill(self, size):
        extra = self.stream.read(size)
        self.eof = not extra
        self.data = self.data[self.pos :] + extra
        self.pos = 0

    def peek(self):
        while True:
            while self.pos < len(self.data) and self.data[self.pos] in " \t\n\r":
                self.pos += 1
            if self.pos < len(self.data):
                return self.data[self.pos]
            if self.eof:
                return ""
            self.refill(self.chunk_size)

    def take(self, char):
        if self.peek() != char:
            raise ValueError(f"Truncated or malformed Chrome trace, expected {char!r}")
        self.pos += 1

    def value(self):
        if not self.peek():
            raise ValueError("Truncated Chrome trace")
        while True:
            try:
                item, end = self.decoder.raw_decode(self.data, self.pos)
            except json.JSONDecodeError:
                if self.eof:
                    raise
            else:
                if end - self.pos > self.max_item:
                    raise ValueError("Trace item too large")
                # A scalar number can be split at a digit, exponent or decimal point.
                if (
                    self.eof
                    or not isinstance(item, (int, Decimal))
                    or (end < len(self.data) and self.data[end] not in ".eE+-0123456789")
                ):
                    self.pos = end
                    return item
            remaining = len(self.data) - self.pos
            if remaining > self.max_item:
                raise ValueError("Malformed or oversized trace item")
            self.refill(max(self.chunk_size, remaining))

    def array(self):
        self.take("[")
        if self.peek() == "]":
            raise ValueError("Empty traceEvents array")
        while True:
            event = self.value()
            if not isinstance(event, dict):
                raise ValueError("Malformed Chrome event")
            yield event
            if self.peek() == "]":
                self.take("]")
                return
            self.take(",")

    def events(self):
        self.distributed_info = None
        if self.peek() == "[":
            yield from self.array()
        else:
            self.take("{")
            seen = set()
            while True:
                key = self.value()
                if not isinstance(key, str) or key in seen:
                    raise ValueError("Invalid or duplicate top-level trace key")
                seen.add(key)
                self.take(":")
                if key == "traceEvents":
                    yield from self.array()
                elif key == "distributedInfo":
                    self.distributed_info = self.value()
                else:
                    self.value()
                if self.peek() == "}":
                    break
                self.take(",")
            self.take("}")
            if "traceEvents" not in seen:
                raise ValueError("Missing traceEvents in Chrome trace")
        if self.peek():
            raise ValueError("Trailing data after trace")
