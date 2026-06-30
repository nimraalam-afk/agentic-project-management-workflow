"""Demo for AugmentedPromptAgent."""

import os
from dotenv import load_dotenv
from workflow_agents.base_agents import AugmentedPromptAgent

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY is not set in the environment")

prompt = "What is the capital of France?"
persona = "You are a college professor; your answers always start with: 'Dear students,'"

augmented_agent = AugmentedPromptAgent(openai_api_key=openai_api_key, persona=persona)
augmented_agent_response = augmented_agent.respond(prompt)

print(augmented_agent_response)
print(
    "\nExplanation:\n"
    "The agent used the model's general knowledge because no external knowledge source was provided. "
    "The persona system prompt shaped the tone and opening of the response."
)
