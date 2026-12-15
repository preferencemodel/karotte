from pydantic import BaseModel

# A scoring event can contain four million characters of metadata, plus
# JSON escaping, keys and resource samples.
MAX_EVENT_BYTES = 64 * 1024 * 1024


class WebSocketConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8001
