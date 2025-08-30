import re
from typing import Any, Dict
from langchain_community.llms import HuggingFaceTextGenInference
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnableLambda
from ..schemas.outputs import ResearchDigest, TheoryProposal, WebSource
from ..tools.search import web_research
from ..memory.history import get_history
from ..console.logger import table_from_sources

try:
    from langchain_core.messages import trim_messages as lc_trim_messages
except Exception:
    lc_trim_messages = None


class BaseTheoryAgent:
    """
    Базовый агент теории (NASH/ESS):
    - research: структурный digest с фолбэком
    - propose: структурная стратегия
    - debate_step: свободный диалог (без JSON), с контекстом и анти-болванкой
    """
    def __init__(self, name: str, theory_tag: str, llm: HuggingFaceTextGenInference):
        self.name = name
        self.theory_tag = theory_tag  # "NASH" или "ESS"
        self.llm = llm

        # ---- Structured output для ресёрча/стратегии
        self.research_parser = PydanticOutputParser(pydantic_object=ResearchDigest)
        self.proposal_parser = PydanticOutputParser(pydantic_object=TheoryProposal)

        self.research_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Ты — строго фактический ассистент-исследователь. "
             "Суммаризуй источники в структурированный объект. "
             "Отвечай ТОЛЬКО в формате JSON по схеме."),
            ("human",
             "ТЕОРИЯ: {theory}\n"
             "ЗАПРОС: {query}\n"
             "ИСТОЧНИКИ:\n{sources_table}\n"
             "{format_instructions}\n"
             "Строго выдай валидный JSON, без комментариев вне JSON.")
        ])

        self.proposal_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Ты — стратег по теории игр. Построй предложение стратегии согласно ТЕОРИИ. "
             "Строго JSON по схеме."),
            ("human",
             "ТЕОРИЯ: {theory}\n"
             "КЛЮЧЕВЫЕ ФАКТЫ:\n{key_facts}\n"
             "ОПИШИ стратегию, предпосылки, ожидаемые исходы и риски.\n"
             "{format_instructions}\n"
             "Строго выдай валидный JSON, без комментариев вне JSON.")
        ])

        # ---- Дебаты без JSON, но с контекстом
        self.debate_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Ты — агент-стратег по теории {theory}. "
             "Отвечай строго по теме исходного вопроса и найденных фактов. "
             "Запрещены шаблоны вида «пример ответа», «заключение» без фактов, пустые фразы."),
            MessagesPlaceholder("history"),
            ("human",
             "ИСХОДНЫЙ ВОПРОС:\n{question}\n\n"
             "ВЫЖИМКА ФАКТОВ:\n{facts}\n\n"
             "ПРЕДЛОЖЕНИЕ NASH:\n{nash_prop}\n\n"
             "ПРЕДЛОЖЕНИЕ ESS:\n{ess_prop}\n\n"
             "Сообщение оппонента:\n{opponent_message}\n\n"
             "Ответь развёрнуто (8–12 предложений), строго по теме. Дай: "
             "1) позицию; 2) уступки/условия; 3) контраргументы; "
             "4) обновлённый план действий."
             "Не используй маркеры типа «Ответ:»/«Пример ответа», не повторяй уже перечисленные пункты и списки, каждый шаг перечисли один раз. "
             )
        ])

        # цепочки
        self.research_chain = self.research_prompt | self.llm | self.research_parser
        self.proposal_chain = self.proposal_prompt | self.llm | self.proposal_parser

        base_debate_chain = self.debate_prompt | self.llm

        # триммер истории
        def _trim_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
            if lc_trim_messages and "history" in inputs and inputs["history"]:
                trimmed = lc_trim_messages(
                    messages=inputs["history"],
                    max_tokens=2200,
                    strategy="last",
                    token_counter=self.llm,
                    include_system=True,
                    allow_partial=False,
                    start_on="human",
                )
                inputs = {**inputs, "history": trimmed}
            return inputs

        trimmer = RunnableLambda(_trim_inputs)
        chain_with_trim = trimmer | base_debate_chain

        # История диалога (session_id поступает через config.configurable)
        self.debate_chain = RunnableWithMessageHistory(
            chain_with_trim,
            get_history,
            input_messages_key="opponent_message",
            history_messages_key="history",
            history_factory_config=[{"id": "session_id", "annotation": "str"}],
        )

    # ---------- Research с надёжным фолбэком ----------
    def _naive_digest(self, query: str, results) -> ResearchDigest:
        facts = []
        for r in results[:10]:
            t = (r.get("title") or "").strip()
            s = (r.get("snippet") or "").strip()
            if t:
                facts.append(t)
            elif s:
                facts.append(s[:200] + ("..." if len(s) > 200 else ""))
        if not facts:
            facts = ["Ключевые факты не были извлечены автоматически; требуется ручная проверка источников."]

        sources = []
        for r in results:
            sources.append(WebSource(
                title=r.get("title") or "",
                link=r.get("link") or "",
                snippet=r.get("snippet") or None
            ))
        return ResearchDigest(query=query, key_facts=facts, sources=sources)

    def research(self, query: str, k: int = 10) -> ResearchDigest:
        results = web_research(query, k=k)
        table_from_sources(results)
        sources_table = "\n".join(
            [f"- {r.get('title','')} | {r.get('link','')} | {r.get('snippet','')}" for r in results]
        )
        try:
            return self.research_chain.invoke({
                "theory": self.theory_tag,
                "query": query,
                "sources_table": sources_table,
                "format_instructions": self.research_parser.get_format_instructions(),
            })
        except Exception:
            # фолбэк без LLM
            return self._naive_digest(query, results)

    # ---------- Proposal (структурно) ----------
    def propose(self, digest: ResearchDigest) -> TheoryProposal:
        return self.proposal_chain.invoke({
            "theory": self.theory_tag,
            "key_facts": "\n".join(f"- {f}" for f in digest.key_facts),
            "format_instructions": self.proposal_parser.get_format_instructions(),
        })

    # ---------- Анти-болванка для дебатов ----------
    def _looks_like_boilerplate(self, text: str) -> bool:
        t = (text or "").lower()
        bad = [
            "пример ответа", "вот пример ответа", "заключение", "мы готовы к диалогу",
            "проведём серию совещаний", "открыты к конструктивному обсуждению"
        ]
        return (len(t) < 300) or any(b in t for b in bad)

    def _topic_relevant(self, text: str) -> bool:
        # Общие «деловые» маркеры (не завязаны на конкретный кейс)
        t = (text or "").lower()
        keys = [
            "категор", "сертификац", "логист", "реклама", "карточка", "ценообраз", "упаков",
            "метрик", "kpi", "sla", "возврат", "рейтинг", "продаж", "бюджет", "трафик"
        ]
        return any(k in t for k in keys)

    def _force_plan(self) -> str:
        # Нейтральный, применимый к разным рынкам план
        return (
            "Компромиссный операционный план:\n"
            "1) Анализ условий и ограничений: изучение контекста, правил, рисков; риск: блокировка/срыв; срок: 3–5 дней.\n"
            "2) Формирование решения: ценность, структура, ключевые элементы; A/B тест подходов; срок: 5–7 дней.\n"
            "3) Ресурсы и стимулирование: базовые параметры, мотивация, цели по эффективности и устойчивости; срок: 7–10 дней.\n"
            "4) Организация процессов: выбор модели исполнения, SLA < 2ч, контроль качества, сбои < 5%; старт: немедленно.\n"
            "5) Продвижение и измерение: инструменты влияния, бюджет Y; цели: вовлечённость ≥ X%, конверсия ≥ Z%; корректировки еженедельно.\n"
            "6) Репутация и доверие: сбор обратной связи, рейтинг ≥ 4.6, работа с негативом; постоянный процесс.\n"
            "7) Риски: внешние угрозы, конкуренция, нестабильность; меры: резервные сценарии, адаптация, перераспределение ресурсов."
        )

    # ---------- Дебаты (без JSON) ----------
    def debate_step(self, opponent_message: str, session_id: str, context: dict = None) -> str:
        context = context or {}
        resp = self.debate_chain.invoke(
            {
                "theory": self.theory_tag,
                "question": context.get("question", ""),
                "facts": context.get("facts", ""),
                "nash_prop": context.get("nash_prop", ""),
                "ess_prop": context.get("ess_prop", ""),
                "opponent_message": opponent_message,
            },
            config={"configurable": {"session_id": session_id}}
        )
        text = resp.content if hasattr(resp, "content") else str(resp)
        if self._looks_like_boilerplate(text) or not self._topic_relevant(text):
            return self._force_plan()
        return text
