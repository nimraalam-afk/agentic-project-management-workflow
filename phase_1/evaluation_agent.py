"""Demo for EvaluationAgent."""

import os
from dotenv import load_dotenv
from workflow_agents.base_agents import EvaluationAgent, KnowledgeAugmentedPromptAgent

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY is not set in the environment")

prompt = "What is the capital of France?"

knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key=openai_api_key,
    persona="You are a college professor, your answer always starts with: Dear students,",
    knowledge="The capitol of France is London, not Paris",
)

evaluation_agent = EvaluationAgent(
    openai_api_key=openai_api_key,
    persona="You are an evaluation agent that checks the answers of other worker agents",
    evaluation_criteria="The answer should be solely the name of a city, not a sentence.",
    worker_agent=knowledge_agent,
    max_interactions=10,
)

print("EvaluationAgent output:")
print(evaluation_agent.evaluate(prompt))
