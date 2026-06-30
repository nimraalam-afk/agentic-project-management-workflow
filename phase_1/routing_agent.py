"""Demo for RoutingAgent."""

import os
from dotenv import load_dotenv
from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent, RoutingAgent

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY is not set in the environment")

texas_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key=openai_api_key,
    persona="You are a college professor",
    knowledge="You know everything about Texas",
)

europe_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key=openai_api_key,
    persona="You are a college professor",
    knowledge="You know everything about Europe",
)

math_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key=openai_api_key,
    persona="You are a college math professor",
    knowledge="You know everything about math, extract formulas from prompts with numbers, and show the answer without explanation",
)

routing_agent = RoutingAgent(
    openai_api_key,
    [
        {
            "name": "Texas Agent",
            "description": "Answer a question about Texas",
            "func": lambda prompt: texas_agent.respond(prompt),
        },
        {
            "name": "Europe Agent",
            "description": "Answer a question about Europe",
            "func": lambda prompt: europe_agent.respond(prompt),
        },
        {
            "name": "Math Agent",
            "description": "When a prompt contains numbers, respond with a math formula",
            "func": lambda prompt: math_agent.respond(prompt),
        },
    ],
)

for prompt in [
    "Tell me about the history of Rome, Texas",
    "Tell me about the history of Rome, Italy",
    "One story takes 2 days, and there are 20 stories",
]:
    print(f"Prompt: {prompt}")
    print(routing_agent.route(prompt))
    print("-" * 80)
