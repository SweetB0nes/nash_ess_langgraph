from langchain_community.llms import HuggingFaceTextGenInference
from .base import BaseTheoryAgent

class NashAgent(BaseTheoryAgent):
    def __init__(self, llm: HuggingFaceTextGenInference):
        super().__init__(name="Nash Agent", theory_tag="NASH", llm=llm)
