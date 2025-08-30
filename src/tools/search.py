from typing import List, Dict
from langchain_community.tools import DuckDuckGoSearchRun

_ddg = DuckDuckGoSearchRun()

def web_research(query: str, k: int = 5) -> List[Dict]:
    """Возвращает список словарей: title, link, snippet."""
    raw = _ddg.invoke({"query": query, "max_results": k})
    if isinstance(raw, list):
        return [{"title": r.get("title",""), "link": r.get("href",""), "snippet": r.get("body","")} for r in raw][:k]
    items = []
    for line in str(raw).split("\n"):
        if line.strip():
            items.append({"title": line[:80], "link": "", "snippet": line})
    return items[:k]
