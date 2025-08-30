from pydantic import BaseModel, Field, AliasChoices
from typing import List, Optional, Literal

class WebSource(BaseModel):
    title: str
    link: str
    snippet: Optional[str] = None

class ResearchDigest(BaseModel):
    query: str
    key_facts: List[str] = Field(..., description="Список ключевых фактов по теме.")
    sources: List[WebSource]

class TheoryProposal(BaseModel):
    theory: Literal["NASH","ESS"]
    assumptions: List[str]
    proposed_strategy: str
    expected_outcomes: List[str]
    risk_notes: List[str]

class DebateTurn(BaseModel):
    agent: Literal["NASH","ESS"]
    # делаем поля терпимее к пропускам малой моделью
    position: str = "—"
    concessions: List[str] = []
    counterpoints: List[str] = []
    # принимаем и updated_strategy, и strategy, и plan
    updated_strategy: str = Field(
        ...,
        validation_alias=AliasChoices("updated_strategy", "strategy", "plan")
    )
    is_converged: bool = False
    confidence: float = Field(0.7, ge=0.0, le=1.0)
