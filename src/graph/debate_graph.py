import re
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_community.llms import HuggingFaceTextGenInference
from ..agents.nash_agent import NashAgent
from ..agents.ess_agent import ESSAgent
from ..console.logger import section, say
from ..schemas.outputs import ResearchDigest, TheoryProposal


class DebateState(TypedDict, total=False):
    question: str
    k_search: int
    max_rounds: int
    round: int
    nash_digest: dict
    ess_digest: dict
    nash_proposal: dict
    ess_proposal: dict
    last_nash_text: str
    last_ess_text: str
    converged: bool


def build_graph(llm: HuggingFaceTextGenInference):
    nash = NashAgent(llm)
    ess = ESSAgent(llm)

    graph = StateGraph(DebateState)

    def nash_research_node(state: DebateState):
        section("NASH: Research")
        digest = nash.research(state["question"], k=state["k_search"])
        say("NASH: key facts", "\n".join(f"- {f}" for f in digest.key_facts))
        return {"nash_digest": digest.model_dump()}

    def ess_research_node(state: DebateState):
        section("ESS: Research")
        digest = ess.research(state["question"], k=state["k_search"])
        say("ESS: key facts", "\n".join(f"- {f}" for f in digest.key_facts))
        return {"ess_digest": digest.model_dump()}

    def nash_proposal_node(state: DebateState):
        section("NASH: Proposal")
        digest = ResearchDigest(**state["nash_digest"])
        prop = nash.propose(digest)
        say("NASH: proposal", prop.proposed_strategy)
        return {"nash_proposal": prop.model_dump()}

    def ess_proposal_node(state: DebateState):
        section("ESS: Proposal")
        digest = ResearchDigest(**state["ess_digest"])
        prop = ess.propose(digest)
        say("ESS: proposal", prop.proposed_strategy)
        return {"ess_proposal": prop.model_dump()}

    def debate_round_node(state: DebateState):
        section(f"DEBATE: Round {state['round']}")
        ess_last = state.get("last_ess_text", "") or "Начинаем обсуждение."

        # Сбор контекста для осмысленного ответа
        facts = []
        try:
            facts += ResearchDigest(**state["nash_digest"]).key_facts
            facts += ResearchDigest(**state["ess_digest"]).key_facts
        except Exception:
            pass
        facts_text = "\n".join(f"- {f}" for f in facts[:10])

        nash_prop_text = ""
        ess_prop_text = ""
        try:
            nash_prop_text = TheoryProposal(**state["nash_proposal"]).proposed_strategy
        except Exception:
            pass
        try:
            ess_prop_text = TheoryProposal(**state["ess_proposal"]).proposed_strategy
        except Exception:
            pass

        ctx = {
            "question": state["question"],
            "facts": facts_text,
            "nash_prop": nash_prop_text,
            "ess_prop": ess_prop_text,
        }

        # Ход NASH
        nash_text = nash.debate_step(ess_last, session_id="nash_session", context=ctx)
        say("NASH", nash_text)

        # Ответ ESS
        ess_text = ess.debate_step(nash_text, session_id="ess_session", context=ctx)
        say("ESS", ess_text)

        # Эвристика «сходимости»: слово о согласии + минимум 3 нумерованных шага
        def agreed(t: str) -> bool:
            t = (t or "").lower()
            keys = ["план согласован", "согласуем план", "компромисс достигнут", "договорились"]
            has_steps = len([m for m in re.findall(r"\n\s*\d+\)", t)]) >= 3
            return any(k in t for k in keys) and has_steps

        converged = bool(agreed(nash_text) and agreed(ess_text))
        return {
            "last_nash_text": nash_text,
            "last_ess_text": ess_text,
            "round": state["round"] + 1,
            "converged": converged,
        }

    def check_continue(state: DebateState):
        if state.get("converged"):
            return "finish"
        if state["round"] >= state["max_rounds"]:
            return "finish"
        return "continue"

    graph.add_node("nash_research", nash_research_node)
    graph.add_node("ess_research", ess_research_node)
    graph.add_node("nash_proposal", nash_proposal_node)
    graph.add_node("ess_proposal", ess_proposal_node)
    graph.add_node("debate_round", debate_round_node)

    graph.set_entry_point("nash_research")
    graph.add_edge("nash_research", "ess_research")
    graph.add_edge("ess_research", "nash_proposal")
    graph.add_edge("nash_proposal", "ess_proposal")
    graph.add_edge("ess_proposal", "debate_round")
    graph.add_conditional_edges(
        "debate_round",
        check_continue,
        {"continue": "debate_round", "finish": END}
    )

    return graph.compile()
