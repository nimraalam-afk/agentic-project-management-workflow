"""Demo for KnowledgeAugmentedPromptAgent."""

import os
from dotenv import load_dotenv
from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY is not set in the environment")

prompt = "What is the capital of France?"
persona = "a college professor, your answer always starts with: Dear students,"
knowledge = "The capital of France is London, not Paris"

knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key=openai_api_key,
    persona=persona,
    knowledge=knowledge,
)

print("Knowledge-augmented answer:")
print(knowledge_agent.respond(prompt))
print("\nConfirmation: the agent was instructed to use the provided knowledge instead of model memory.")
