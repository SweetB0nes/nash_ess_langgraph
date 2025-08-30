from typing import List, Optional
from pydantic import BaseModel, Field

class UserQuestion(BaseModel):
    question: str = Field(..., description="Вопрос пользователя, который должны разобрать агенты.")
    max_rounds: int = Field(3, ge=1, le=12, description="Максимум раундов диалога между агентами.")
    k_search: int = Field(5, ge=1, le=10, description="Сколько результатов поиска забирать.")
