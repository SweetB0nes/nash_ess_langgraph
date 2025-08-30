from collections import defaultdict
from typing import Dict
from langchain_core.chat_history import InMemoryChatMessageHistory

_session_store: Dict[str, InMemoryChatMessageHistory] = defaultdict(InMemoryChatMessageHistory)

def get_history(session_id: str) -> InMemoryChatMessageHistory:
    return _session_store[session_id]
