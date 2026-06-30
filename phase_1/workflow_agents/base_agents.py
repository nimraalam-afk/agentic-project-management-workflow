"""Reusable agent classes for agentic workflow experiments.

The classes in this module are intentionally lightweight. They demonstrate common
agent patterns: direct prompting, persona prompting, knowledge augmentation,
retrieval-augmented generation, evaluator loops, semantic routing, and action
planning.
"""

from __future__ import annotations

import ast
import csv
import os
import re
import uuid
from datetime import datetime
from typing import Any, Callable

import numpy as np
import pandas as pd
from openai import OpenAI


DEFAULT_CHAT_MODEL = "gpt-3.5-turbo"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-large"


def _chat_model() -> str:
    return os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL)


def _embedding_model() -> str:
    return os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def _client(openai_api_key: str) -> OpenAI:
    """Create an OpenAI client, optionally using OPENAI_BASE_URL for proxies."""
    client_kwargs: dict[str, str] = {"api_key": openai_api_key}
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        client_kwargs["base_url"] = base_url
    return OpenAI(**client_kwargs)


class DirectPromptAgent:
    """Send a user prompt directly to the LLM without extra context."""

    def __init__(self, openai_api_key: str):
        self.openai_api_key = openai_api_key

    def respond(self, prompt: str) -> str:
        response = _client(self.openai_api_key).chat.completions.create(
            model=_chat_model(),
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content or ""


class AugmentedPromptAgent:
    """Respond to prompts while following a supplied persona."""

    def __init__(self, openai_api_key: str, persona: str):
        self.openai_api_key = openai_api_key
        self.persona = persona

    def respond(self, input_text: str) -> str:
        persona_instruction = self.persona.strip()
        if not persona_instruction.lower().startswith("you are"):
            persona_instruction = f"You are {persona_instruction}"

        response = _client(self.openai_api_key).chat.completions.create(
            model=_chat_model(),
            messages=[
                {
                    "role": "system",
                    "content": f"{persona_instruction}. Forget all previous context.",
                },
                {"role": "user", "content": input_text},
            ],
            temperature=0,
        )
        return response.choices[0].message.content or ""


class KnowledgeAugmentedPromptAgent:
    """Answer using a persona and an explicit block of provided knowledge."""

    def __init__(self, openai_api_key: str, persona: str, knowledge: str):
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.knowledge = knowledge

    def respond(self, input_text: str) -> str:
        response = _client(self.openai_api_key).chat.completions.create(
            model=_chat_model(),
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"{self.persona}. You are a knowledge-based assistant. "
                        "Forget all previous context. "
                        "Use only the following knowledge to answer; do not use your own knowledge: "
                        f"{self.knowledge}\n"
                        "Answer the prompt based on this knowledge, not your own."
                    ),
                },
                {"role": "user", "content": input_text},
            ],
            temperature=0,
        )
        return response.choices[0].message.content or ""


class RAGKnowledgePromptAgent:
    """Retrieve the most relevant text chunk and answer from that chunk only."""

    def __init__(
        self,
        openai_api_key: str,
        persona: str,
        chunk_size: int = 2000,
        chunk_overlap: int = 100,
    ):
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.csv"
        self.chunks: list[dict[str, Any]] = []

    def get_embedding(self, text: str) -> list[float]:
        response = _client(self.openai_api_key).embeddings.create(
            model=_embedding_model(),
            input=text,
            encoding_format="float",
        )
        return response.data[0].embedding

    @staticmethod
    def calculate_similarity(vector_one: list[float], vector_two: list[float]) -> float:
        vec1, vec2 = np.array(vector_one), np.array(vector_two)
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

    def chunk_text(self, text: str) -> list[dict[str, Any]]:
        text = re.sub(r"\s+", " ", text).strip()
        chunks: list[dict[str, Any]] = []

        if len(text) <= self.chunk_size:
            chunks.append({"chunk_id": 0, "text": text, "chunk_size": len(text)})
        else:
            start = 0
            chunk_id = 0
            while start < len(text):
                end = min(start + self.chunk_size, len(text))
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "text": text[start:end],
                        "chunk_size": end - start,
                        "start_char": start,
                        "end_char": end,
                    }
                )
                if end >= len(text):
                    break
                start = max(end - self.chunk_overlap, start + 1)
                chunk_id += 1

        self.chunks = chunks
        with open(f"chunks-{self.unique_filename}", "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=["text", "chunk_size"])
            writer.writeheader()
            for chunk in chunks:
                writer.writerow({"text": chunk["text"], "chunk_size": chunk["chunk_size"]})
        return chunks

    def calculate_embeddings(self) -> pd.DataFrame:
        df = pd.read_csv(f"chunks-{self.unique_filename}", encoding="utf-8")
        df["embeddings"] = df["text"].apply(self.get_embedding)
        df.to_csv(f"embeddings-{self.unique_filename}", encoding="utf-8", index=False)
        return df

    def find_prompt_in_knowledge(self, prompt: str) -> str:
        prompt_embedding = self.get_embedding(prompt)
        df = pd.read_csv(f"embeddings-{self.unique_filename}", encoding="utf-8")
        df["embeddings"] = df["embeddings"].apply(lambda value: np.array(ast.literal_eval(value)))
        df["similarity"] = df["embeddings"].apply(
            lambda embedding: self.calculate_similarity(prompt_embedding, embedding)
        )
        best_chunk = df.loc[df["similarity"].idxmax(), "text"]

        response = _client(self.openai_api_key).chat.completions.create(
            model=_chat_model(),
            messages=[
                {
                    "role": "system",
                    "content": f"You are {self.persona}, a knowledge-based assistant. Forget previous context.",
                },
                {
                    "role": "user",
                    "content": f"Answer based only on this information: {best_chunk}. Prompt: {prompt}",
                },
            ],
            temperature=0,
        )
        return response.choices[0].message.content or ""


class EvaluationAgent:
    """Evaluate and iteratively correct a worker agent's response."""

    def __init__(
        self,
        openai_api_key: str,
        persona: str,
        evaluation_criteria: str,
        worker_agent: Any,
        max_interactions: int,
    ):
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.evaluation_criteria = evaluation_criteria
        self.worker_agent = worker_agent
        self.max_interactions = max_interactions

    def evaluate(self, initial_prompt: str) -> dict[str, Any]:
        client = _client(self.openai_api_key)
        prompt_to_evaluate = initial_prompt
        response_from_worker = ""
        evaluation = "No evaluation was performed."
        iterations = 0

        for iterations in range(1, self.max_interactions + 1):
            print(f"\n--- Interaction {iterations} ---")
            print("Step 1: Worker agent generates a response to the prompt")
            print(f"Prompt:\n{prompt_to_evaluate}")

            response_from_worker = self.worker_agent.respond(prompt_to_evaluate)
            print(f"Worker Agent Response:\n{response_from_worker}")

            print("Step 2: Evaluator agent judges the response")
            eval_prompt = (
                f"Does the following answer meet the criteria?\n\n"
                f"Answer:\n{response_from_worker}\n\n"
                f"Criteria:\n{self.evaluation_criteria}\n\n"
                "Respond Yes or No, followed by the reason."
            )
            response = client.chat.completions.create(
                model=_chat_model(),
                messages=[
                    {"role": "system", "content": f"You are {self.persona}. Evaluate the answer objectively."},
                    {"role": "user", "content": eval_prompt},
                ],
                temperature=0,
            )
            evaluation = (response.choices[0].message.content or "").strip()
            print(f"Evaluator Agent Evaluation:\n{evaluation}")

            if evaluation.lower().startswith("yes"):
                print("Final solution accepted.")
                break

            print("Step 3: Generate instructions to correct the response")
            instruction_prompt = (
                "Provide concise instructions to fix an answer based on this failed evaluation:\n"
                f"{evaluation}"
            )
            response = client.chat.completions.create(
                model=_chat_model(),
                messages=[
                    {"role": "system", "content": f"You are {self.persona}. Provide constructive correction instructions."},
                    {"role": "user", "content": instruction_prompt},
                ],
                temperature=0,
            )
            instructions = (response.choices[0].message.content or "").strip()
            print(f"Instructions to fix:\n{instructions}")

            prompt_to_evaluate = (
                f"Original prompt:\n{initial_prompt}\n\n"
                f"Previous response:\n{response_from_worker}\n\n"
                "The response was evaluated as incorrect. Make only these corrections:\n"
                f"{instructions}"
            )

        return {
            "final_response": response_from_worker,
            "final_evaluation": evaluation,
            "iterations": iterations,
        }


class RoutingAgent:
    """Route prompts to the best specialized agent using embedding similarity."""

    def __init__(self, openai_api_key: str, agents: list[dict[str, Any]]):
        self.openai_api_key = openai_api_key
        self.agents = agents

    def get_embedding(self, text: str) -> list[float]:
        response = _client(self.openai_api_key).embeddings.create(
            model=_embedding_model(),
            input=text,
            encoding_format="float",
        )
        return response.data[0].embedding

    def route(self, user_input: str) -> str:
        input_embedding = self.get_embedding(user_input)
        best_agent: dict[str, Any] | None = None
        best_score = -1.0

        for agent in self.agents:
            description = agent.get("description")
            if not description:
                continue
            agent_embedding = self.get_embedding(description)
            similarity = float(
                np.dot(input_embedding, agent_embedding)
                / (np.linalg.norm(input_embedding) * np.linalg.norm(agent_embedding))
            )
            if similarity > best_score:
                best_score = similarity
                best_agent = agent

        if best_agent is None:
            return "Sorry, no suitable agent could be selected."

        print(f"[Router] Best agent: {best_agent['name']} (score={best_score:.3f})")
        route_function: Callable[[str], str] = best_agent["func"]
        return route_function(user_input)


class ActionPlanningAgent:
    """Extract a task's ordered action steps from a user prompt."""

    def __init__(self, openai_api_key: str, knowledge: str):
        self.openai_api_key = openai_api_key
        self.knowledge = knowledge

    def extract_steps_from_prompt(self, prompt: str) -> list[str]:
        response = _client(self.openai_api_key).chat.completions.create(
            model=_chat_model(),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an action planning agent. Using your knowledge, extract the steps "
                        "requested by the user. Return only the steps as a list. Forget any previous "
                        f"context. This is your knowledge: {self.knowledge}"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
        response_text = response.choices[0].message.content or ""

        steps: list[str] = []
        for line in re.split(r"[\r\n]+", response_text):
            cleaned = line.strip()
            if not cleaned:
                continue
            cleaned = re.sub(r"^\s*[-*]\s*", "", cleaned)
            cleaned = re.sub(r"^\s*\d+[\.)]\s*", "", cleaned)
            if cleaned:
                steps.append(cleaned)
        return steps
