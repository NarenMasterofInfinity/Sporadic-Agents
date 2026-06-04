from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional


class OllamaClientError(RuntimeError):
    """Raised when the Ollama API cannot complete a request."""


@dataclass
class OllamaLLMClient:
    """
    Minimal client for a local Ollama server.

    Default model is `gemma3:4b`, which the user requested.
    The client uses only the standard library so it works without extra
    dependencies.
    """

    model: str = "gemma3:4b"
    base_url: str = "http://localhost:11434"
    timeout: float = 120.0

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}{path}"
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise OllamaClientError(f"Failed to reach Ollama at {url}: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise OllamaClientError(f"Invalid JSON response from Ollama at {url}") from exc

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Single-prompt completion API.
        """
        payload: Dict[str, Any] = {"model": self.model, "prompt": prompt, "stream": False}
        if system:
            payload["system"] = system
        if options:
            payload["options"] = options

        response = self._post("/api/generate", payload)
        return response.get("response", "")

    def chat(
        self,
        messages: Iterable[Dict[str, str]],
        *,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Chat-completions style API.
        `messages` should be a list of dicts with `role` and `content`.
        """
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
        }
        if options:
            payload["options"] = options

        response = self._post("/api/chat", payload)
        return response.get("message", {}).get("content", "")


@dataclass
class Agent:
    """
    Small agent wrapper around the shared Ollama client.

    Each agent can have its own system prompt while sharing the same model.
    """

    name: str
    client: OllamaLLMClient
    system_prompt: str
    history: List[Dict[str, str]] = field(default_factory=list)

    def ask(self, user_message: str) -> str:
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_message})

        reply = self.client.chat(messages)

        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def reset(self) -> None:
        self.history.clear()


@dataclass
class AgentPool:
    """
    Container for multiple agents that all share one Ollama client.
    """

    client: OllamaLLMClient
    agents: Dict[str, Agent] = field(default_factory=dict)

    def add_agent(self, name: str, system_prompt: str) -> Agent:
        agent = Agent(name=name, client=self.client, system_prompt=system_prompt)
        self.agents[name] = agent
        return agent

    def get_agent(self, name: str) -> Agent:
        if name not in self.agents:
            raise KeyError(f"Unknown agent: {name}")
        return self.agents[name]


if __name__ == "__main__":
    client = OllamaLLMClient()
    analyst = Agent(
        name="analyst",
        client=client,
        system_prompt="You are a concise technical analyst. Answer directly.",
    )
    planner = Agent(
        name="planner",
        client=client,
        system_prompt="You turn ideas into short execution plans.",
    )

    print("Analyst:", analyst.ask("Summarize the tradeoffs of using multiple agents with a shared LLM client."))
    print("Planner:", planner.ask("Propose a 3-step workflow for these agents."))
