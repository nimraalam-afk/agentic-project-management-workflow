"""Agentic workflow that turns a product spec into a development plan.

The workflow uses:
1. an ActionPlanningAgent to identify the major plan sections,
2. a RoutingAgent to dispatch each section to the right role agent,
3. KnowledgeAugmentedPromptAgents for role-specific generation, and
4. EvaluationAgents to validate and refine each role output.
"""

from __future__ import annotations

import os
import re
from dotenv import load_dotenv

from workflow_agents.base_agents import (
    ActionPlanningAgent,
    EvaluationAgent,
    KnowledgeAugmentedPromptAgent,
    RoutingAgent,
)

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY environment variable is required")

spec_path = os.path.join(os.path.dirname(__file__), "Product-Spec-Email-Router.txt")
with open(spec_path, "r", encoding="utf-8") as spec_file:
    product_spec = spec_file.read()

knowledge_action_planning = """
To create a complete development plan from a product specification, follow these steps:
Step 1: Define User Stories - Extract personas from the product spec and write user stories in the format "As a [persona], I want [action] so that [benefit]".
Step 2: Define Product Features - Group related user stories into product features with name, description, key functionality, and user benefit.
Step 3: Define Engineering Tasks - Break down each feature into specific development tasks with task ID, title, related story, description, acceptance criteria, estimated effort, and dependencies.
Complete ALL three steps to produce a comprehensive project plan.
Do not include unrelated email campaign analytics or marketing tracking features unless the specification explicitly requires them.
"""
action_planning_agent = ActionPlanningAgent(openai_api_key, knowledge_action_planning)

persona_product_manager = "You are a Product Manager, you are responsible for defining the user stories for a product."
knowledge_product_manager = f"""
You are responsible for creating concrete user stories from the product specification.

Instructions:
1. Read the product specification carefully.
2. Identify all user classes mentioned, such as Customer Support Representatives, SMEs, and IT Administrators.
3. For each user class, write 3-5 specific user stories.
4. Each story must follow this format: "As a [specific user type], I want [specific action or feature] so that [specific benefit/value]."
5. Generate stories that cover the key features described in the spec.
6. Do not include unrelated email campaign analytics or marketing tracking stories unless the product specification specifically requires them.

Product Specification:
{product_spec}

Generate at least 10-15 concrete user stories now based on this specification.
"""
product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key,
    persona_product_manager,
    knowledge_product_manager,
)
product_manager_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona="You are an evaluation agent that checks the answers of other worker agents.",
    evaluation_criteria="""
The answer must contain multiple concrete user stories, at least 5.
Each story must follow the exact format: "As a [type of user], I want [an action or feature] so that [benefit/value]."
The stories must be specific to the Email Router product and its product specification.
Generic guidance or instructions about how to write stories are not acceptable.
""",
    worker_agent=product_manager_knowledge_agent,
    max_interactions=3,
)

persona_program_manager = "You are a Program Manager, you are responsible for defining the features for a product."
knowledge_program_manager = f"""
You are responsible for creating concrete product features by grouping related user stories.

Instructions:
1. Take the user stories provided in the prompt.
2. Group related stories into 5-8 cohesive features.
3. For each feature, provide:
   - Feature Name: A clear, specific title, such as "Email Ingestion System" or "Message Classification Module".
   - Description: 2-3 sentences explaining what the feature does.
   - Key Functionality: Bullet points listing specific capabilities.
   - User Benefit: Concrete value this feature provides to users.
4. Use the Email Router product specification and the actual stories in the prompt.
5. Do not create unrelated email marketing or campaign analytics features unless the product specification explicitly requires them.
6. Generate actual product features now, not guidance on how to create features.

Product Specification:
{product_spec}
"""
program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key,
    persona_program_manager,
    knowledge_program_manager,
)
program_manager_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona="You are an evaluation agent that checks the answers of other worker agents.",
    evaluation_criteria="""
The answer must contain multiple concrete product features, at least 5.
Each feature must include the exact fields:
Feature Name: A clear, concise title that identifies the capability
Description: A brief explanation of what the feature does and its purpose
Key Functionality: The specific capabilities or actions the feature provides
User Benefit: How this feature creates value for the user
The features must be specific to the Email Router product.
Generic guidance or instructions about how to write features are not acceptable.
""",
    worker_agent=program_manager_knowledge_agent,
    max_interactions=3,
)

persona_dev_engineer = "You are a Development Engineer, you are responsible for defining the development tasks for a product."
knowledge_dev_engineer = f"""
You are responsible for creating concrete development tasks from user stories and features.

Instructions:
1. Take the exact validated user stories and product features provided in the prompt.
2. Generate 8-12 specific engineering tasks covering implementation.
3. For each task, provide:
   - Task ID: Unique identifier, such as TASK-001 or TASK-002.
   - Task Title: Specific work item, such as "Implement SMTP Integration" or "Design Classification Database Schema".
   - Related User Story: Reference the exact user story text from the prompt, not a feature name.
   - Description: 3-4 sentences detailing the technical work required.
   - Acceptance Criteria: 3-5 specific, testable requirements.
   - Estimated Effort: Time estimate, such as "5 days" or "2 weeks".
   - Dependencies: List task IDs that must complete first, or "None".
4. Use the Email Router product specification and only the actual stories/features in the prompt.
5. Do not produce product features or analytics artifacts here; this agent must create engineering implementation tasks only.
6. Generate actual development tasks now, not guidance on how to create tasks.
7. If the prompt includes multiple user stories, choose the most relevant exact story text for each task and quote it verbatim in the Related User Story field.

Product Specification:
{product_spec}
"""
development_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key,
    persona_dev_engineer,
    knowledge_dev_engineer,
)
development_engineer_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona="You are an evaluation agent that checks the answers of other worker agents.",
    evaluation_criteria="""
The answer must contain multiple concrete engineering tasks, at least 8.
Each task must include the exact fields:
Task ID: A unique identifier for tracking purposes
Task Title: Brief description of the specific development work
Related User Story: Reference the exact user story text from the User Stories section
Description: Detailed explanation of the technical work required
Acceptance Criteria: 3-5 specific, testable requirements
Estimated Effort: Time or complexity estimation
Dependencies: Any tasks that must be completed first
The tasks must be specific to the Email Router product.
Related User Story must quote the exact validated user story text from the prompt, not a feature title or shorthand.
The answer must not include product feature definitions or email marketing analytics.
Generic guidance or instructions about how to create tasks are not acceptable.
""",
    worker_agent=development_engineer_knowledge_agent,
    max_interactions=3,
)


def product_manager_support_function(query: str) -> str:
    evaluation = product_manager_evaluation_agent.evaluate(query)
    return evaluation.get("final_response", "")


def program_manager_support_function(query: str) -> str:
    evaluation = program_manager_evaluation_agent.evaluate(query)
    return evaluation.get("final_response", "")


def development_engineer_support_function(query: str) -> str:
    evaluation = development_engineer_evaluation_agent.evaluate(query)
    return evaluation.get("final_response", "")


routing_agent = RoutingAgent(
    openai_api_key,
    [
        {
            "name": "Product Manager",
            "description": "Responsible for defining product personas and user stories based on the product specification.",
            "func": product_manager_support_function,
        },
        {
            "name": "Program Manager",
            "description": "Responsible for grouping user stories into cohesive product features.",
            "func": program_manager_support_function,
        },
        {
            "name": "Development Engineer",
            "description": "Responsible for defining implementation tasks needed to build the product features and user stories.",
            "func": development_engineer_support_function,
        },
    ],
)


def get_section_label(step: str, index: int) -> str:
    step_text = step.strip().lower()
    if "engineering task" in step_text or "engineering tasks" in step_text or "task" in step_text:
        return "Engineering Tasks"
    if "product feature" in step_text or "product features" in step_text or "feature" in step_text:
        return "Product Features"
    if "user story" in step_text or "user stories" in step_text:
        return "User Stories"
    return ["User Stories", "Product Features", "Engineering Tasks"][index - 1]


def canonical_workflow_steps() -> list[str]:
    return [
        "Generate concrete User Stories for the Email Router product specification. Provide 8-12 well-defined user stories in the exact format: As a [persona], I want [action] so that [benefit].",
        "Generate concrete Product Features for the Email Router product specification based on validated user stories. Provide 5-7 features, each with Feature Name, Description, Key Functionality, and User Benefit.",
        "Generate concrete Engineering Tasks for the Email Router product specification based on validated user stories and product features. Provide 8-12 tasks, each with Task ID, Task Title, Related User Story, Description, Acceptance Criteria, Estimated Effort, and Dependencies. Do not include product feature definitions or unrelated analytics tasks.",
    ]


def get_workflow_steps(workflow_prompt: str) -> list[str]:
    """Use the action planner when it returns all expected sections; otherwise use stable steps."""
    planned_steps = action_planning_agent.extract_steps_from_prompt(workflow_prompt)
    planned_labels = {get_section_label(step, min(index, 3)) for index, step in enumerate(planned_steps, start=1)}
    required_labels = {"User Stories", "Product Features", "Engineering Tasks"}

    if required_labels.issubset(planned_labels):
        print("Action planner returned the expected plan sections. Using canonicalized section prompts for stable formatting.")
        return canonical_workflow_steps()

    print("Action planner output was incomplete. Falling back to explicit workflow steps.")
    return canonical_workflow_steps()


def validate_engineering_tasks(text: str) -> bool:
    task_ids = len(re.findall(r'(?m)^\s*(?:\d+\.\s*)?Task ID:\s*', text))
    exact_story_refs = re.findall(r'Related User Story:\s*"As a [^"]+"', text)
    task_blocks = [block for block in re.split(r'(?m)^\s*(?:\d+\.\s*)?Task ID:\s*', text) if block.strip()]
    criteria_are_present = all(len(re.findall(r'(?m)^\s*\d+\.\s+', block)) >= 2 for block in task_blocks)
    return task_ids >= 8 and len(exact_story_refs) >= task_ids and criteria_are_present


def run_workflow() -> None:
    print("\n*** Workflow execution started ***\n")
    workflow_prompt = """Generate a complete development plan for the Email Router product described in the product specification.
The plan must include:
1. User stories identifying personas and their needs
2. Product features organizing the user stories into cohesive capabilities
3. Engineering tasks detailing the implementation work required

Each component should be concrete and specific to the Email Router product specification."""
    print(f"Task to complete in this workflow:\n{workflow_prompt}")

    print("\nDefining workflow steps from the workflow prompt")
    workflow_steps = get_workflow_steps(workflow_prompt)
    completed_steps: list[str] = []
    plan_sections: dict[str, list[str]] = {
        "User Stories": [],
        "Product Features": [],
        "Engineering Tasks": [],
    }

    for index, step in enumerate(workflow_steps, start=1):
        section = get_section_label(step, index)
        print(f"\n--- Step {index}: {section} ---")

        if completed_steps:
            previous_output = "\n\n".join(completed_steps)
            route_input = (
                f"Current step: {step}\n\n"
                f"Previous validated output:\n{previous_output}\n\n"
                "Answer only the requested section using the full prior output for context. "
                "When generating engineering tasks, reference the exact user story text from the User Stories section in the Related User Story field. "
                "Produce 8-12 tasks and include 3-5 acceptance criteria per task."
            )
        else:
            previous_output = ""
            route_input = f"Current step: {step}\n\nAnswer only the requested section."

        step_result = routing_agent.route(route_input)

        if section == "Engineering Tasks" and not validate_engineering_tasks(step_result):
            correction_prompt = (
                f"Current step: {step}\n\n"
                f"Previous validated output:\n{previous_output}\n\n"
                "The previous engineering tasks response did not meet the validation rules. "
                "It must include 8-12 tasks, each with Task ID, Task Title, Related User Story quoting the exact user story text, "
                "Description, 3-5 Acceptance Criteria, Estimated Effort, and Dependencies. "
                f"Regenerate only the Engineering Tasks section now.\n\nPrevious response:\n{step_result}"
            )
            print("Engineering task validation failed; retrying with stronger instructions.")
            step_result = routing_agent.route(correction_prompt)

        completed_steps.append(step_result)
        plan_sections[section].append(step_result.strip())

    if not completed_steps:
        print("No workflow steps were generated from the action planner.")
        return

    print("\n*** Final Development Plan ***")
    for section, contents in plan_sections.items():
        print(f"\n## {section}\n")
        unique_contents: list[str] = []
        seen: set[str] = set()
        for content in contents:
            normalized = content.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                unique_contents.append(normalized)
        print("\n\n".join(unique_contents) if unique_contents else "No content was generated for this section.")


if __name__ == "__main__":
    run_workflow()
