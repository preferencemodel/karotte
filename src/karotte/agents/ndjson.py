import json
from typing import Any

from loguru import logger

from karotte.text import escape_surrogates_deep


def parse_json_line(line: str, i: int, tool: str) -> dict[str, Any] | None:
    """Line ``i`` of ``tool``'s output as a JSON object; None, logged, if it isn't one."""
    line = line.strip()
    if not line:
        return None
    try:
        record = escape_surrogates_deep(json.loads(line))
    except (ValueError, RecursionError):
        logger.warning("Skipping unparseable {} line {}: {!r}", tool, i, line[:200])
        return None
    if not isinstance(record, dict):
        logger.warning("Skipping non-object {} line {}.", tool, i)
        return None
    return record
