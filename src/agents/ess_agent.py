from langchain_community.llms import HuggingFaceTextGenInference
from .base import BaseTheoryAgent

class ESSAgent(BaseTheoryAgent):
    def __init__(self, llm: HuggingFaceTextGenInference):
        super().__init__(name="ESS Agent", theory_tag="ESS", llm=llm)
