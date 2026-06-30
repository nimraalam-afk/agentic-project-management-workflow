"""Demo for DirectPromptAgent."""

import os
from dotenv import load_dotenv
from workflow_agents.base_agents import DirectPromptAgent

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY is not set in the environment")

prompt = "What is the Capital of France?"
print("Prompt:", prompt)

direct_agent = DirectPromptAgent(openai_api_key=openai_api_key)
print(direct_agent.respond(prompt))
print("Knowledge source: the model's general knowledge, not an external knowledge source.")
