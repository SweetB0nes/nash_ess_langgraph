import os
import re
import argparse

# Глушим шумные трейсеры/дебаг, чтобы логи были чище
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_DEBUG"] = "0"
os.environ["LANGGRAPH_TRACING"] = "false"

from langchain_community.llms import HuggingFaceTextGenInference

from src.graph.debate_graph import build_graph
from src.console.logger import section, say


def make_llm() -> HuggingFaceTextGenInference:
    """
    Подключение к локальному TGI. Параметры подобраны так, чтобы
    реплики агентов были длиннее и содержательнее.
    """
    return HuggingFaceTextGenInference(
        inference_server_url=os.getenv("TGI_URL", "http://localhost:8080"),
        max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "1400")),  
        top_p=float(os.getenv("TOP_P", "0.9")),
        temperature=float(os.getenv("TEMPERATURE", "0.25")),      
        repetition_penalty=float(os.getenv("REPETITION_PENALTY", "1.18")),  
        streaming=False,
    )


def _extract_steps(text: str, max_steps: int = 5):
    """
    Пытается достать нумерованные шаги вида '1) ...'.
    Если нумерации нет — берёт первые содержательные предложения.
    """
    if not text:
        return []
    steps = re.findall(r"(?:^|\n)\s*\d+\)\s*(.+)", text)
    steps = [s.strip(" -–•\n\r\t") for s in steps if s and len(s.strip()) > 0]
    if not steps:
        # Фолбэк: взять первые 1–5 предложений
        sentences = re.split(r'(?<=[\.\!\?])\s+', text)
        steps = [s.strip() for s in sentences if len(s.strip()) > 0]
    return steps[:max_steps]


def _build_final_conclusion(nash_text: str, ess_text: str, converged: bool) -> str:
    """
    Строит один точный финальный ответ:
    - «Да, агенты договорились. Итог: …»
    - «Нет, агенты не договорились. Закончили на: …»
    """
    if converged:
        # Берём план из того, где шагов больше; если нет нумерации — берём предложения
        n_steps = _extract_steps(nash_text, 5)
        e_steps = _extract_steps(ess_text, 5)
        steps = n_steps if len(n_steps) >= len(e_steps) else e_steps
        summary = "; ".join(steps[:5]) if steps else "план согласован (шаги не выделены)."
        return f"Да, агенты договорились. Итог: {summary}"
    else:
        # Коротко фиксируем расхождения — по одному предложению/фрагменту от каждого
        n1 = _extract_steps(nash_text, 1)
        e1 = _extract_steps(ess_text, 1)
        left = n1[0] if n1 else (nash_text.strip()[:160] + "…" if nash_text else "—")
        right = e1[0] if e1 else (ess_text.strip()[:160] + "…" if ess_text else "—")
        return f"Нет, агенты не договорились. Закончили на: {left} / {right}"


def parse_args():
    parser = argparse.ArgumentParser(description="NASH vs ESS debate runner (LangGraph + TGI).")
    parser.add_argument(
        "--question",
        type=str,
        required=True,
        help="Пользовательский вопрос/задача для агентов.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=4,
        help="Максимум раундов дебатов.",
    )
    parser.add_argument(
        "--ksearch",
        type=int,
        default=10,
        help="Сколько результатов подтягивать на этапе ресёрча.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    section("Init LLM (TGI)")
    llm = make_llm()

    section("Build Graph")
    app = build_graph(llm)

    # Начальное состояние графа
    state = {
        "question": args.question,
        "k_search": args.ksearch,
        "max_rounds": args.rounds,
        "round": 1,
        "converged": False,
    }

    section("RUN")
    final_state = app.invoke(state)

    # Итоговые реплики агентов
    last_nash = final_state.get("last_nash_text", "") or "—"
    last_ess = final_state.get("last_ess_text", "") or "—"
    converged = bool(final_state.get("converged"))

    # Отдельные финальные блоки (по желанию можно оставить/убрать)
    section("RESULT")
    say("NASH (final)", last_nash)
    say("ESS (final)", last_ess)

    # Единый чёткий ответ
    verdict = _build_final_conclusion(last_nash, last_ess, converged)
    section("ONE-LINE VERDICT")
    say("ИТОГ", verdict)


if __name__ == "__main__":
    main()
