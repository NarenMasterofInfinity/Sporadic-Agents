from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from shutil import which
from typing import Callable, List, Sequence

from ollama_client import Agent, OllamaLLMClient

from .prompts import CODING_AGENT_SYSTEM_PROMPT, REPAIR_AGENT_SYSTEM_PROMPT
from .repair_utils import RepairEdit, RepairEditError, apply_repair_edits, parse_repair_response

RUFF_SELECT_RULES = "E9,F"


@dataclass
class ValidationIssue:
    source: str
    message: str


@dataclass
class ValidationStepResult:
    source: str
    command: List[str]
    returncode: int
    stdout: str
    stderr: str


@dataclass
class AgentExchange:
    agent_name: str
    system_prompt: str
    prompt: str
    response: str


@dataclass
class CodeGenerationResult:
    code: str
    attempts: int
    output_path: Path
    run_stdout: str
    run_stderr: str
    validation_issues: List[ValidationIssue]
    execution_returncode: int
    exchanges: List[AgentExchange]
    validation_steps: List[ValidationStepResult]


@dataclass
class ExecutionResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass
class RepairAttemptResult:
    code: str
    extra_issues: List[ValidationIssue]


class CodingWorkflow:
    def __init__(
        self,
        client: OllamaLLMClient,
        *,
        max_repairs: int = 5,
        require_ruff: bool = True,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        self.client = client
        self.max_repairs = max_repairs
        self.require_ruff = require_ruff
        self.logger = logger
        self.coding_agent = Agent(
            name="coding",
            client=client,
            system_prompt=CODING_AGENT_SYSTEM_PROMPT,
        )
        self.repair_agent = Agent(
            name="repair",
            client=client,
            system_prompt=REPAIR_AGENT_SYSTEM_PROMPT,
        )

    def generate_and_run(self, task: str, output_path: str | Path) -> CodeGenerationResult:
        target_path = Path(output_path)
        exchanges: List[AgentExchange] = []
        validation_steps: List[ValidationStepResult] = []
        carry_over_issues: List[ValidationIssue] = []
        code = self._ask_agent(self.coding_agent, task, exchanges)

        for attempt in range(self.max_repairs + 1):
            self._log(f"STEP {attempt + 1}: writing candidate code to {target_path}")
            target_path.write_text(code, encoding="utf-8")
            self._log("STATIC VALIDATION: running py_compile and ruff before execution")
            issues = self._validate(target_path, validation_steps)
            if carry_over_issues:
                issues = [*issues, *carry_over_issues]
                carry_over_issues = []

            if not issues:
                self._log("STATIC VALIDATION PASSED: running generated program for runtime validation")
                completed = self._run_code(target_path)
                self._log_command_result(
                    label="execution",
                    command=[sys.executable, str(target_path)],
                    returncode=completed.returncode,
                    stdout=completed.stdout,
                    stderr=completed.stderr,
                )
                if completed.returncode != 0:
                    if attempt == self.max_repairs:
                        raise RuntimeError(
                            self._format_failure(
                                [ValidationIssue(source="execution", message=self._execution_message(completed))],
                                attempt,
                            )
                        )
                    self._log(
                        f"RUNTIME VALIDATION FAILED: starting repair attempt {attempt + 1} of {self.max_repairs}"
                    )
                    repair_result = self._repair_code(
                        task=task,
                        code=code,
                        issues=[ValidationIssue(source="execution", message=self._execution_message(completed))],
                        exchanges=exchanges,
                    )
                    code = repair_result.code
                    carry_over_issues = repair_result.extra_issues
                    continue
                return CodeGenerationResult(
                    code=code,
                    attempts=attempt,
                    output_path=target_path,
                    run_stdout=completed.stdout,
                    run_stderr=completed.stderr,
                    validation_issues=[],
                    execution_returncode=completed.returncode,
                    exchanges=exchanges,
                    validation_steps=validation_steps,
                )

            if attempt == self.max_repairs:
                raise RuntimeError(self._format_failure(issues, attempt))

            self._log(
                f"STATIC VALIDATION FAILED: starting repair attempt {attempt + 1} of {self.max_repairs}"
            )
            repair_result = self._repair_code(task=task, code=code, issues=issues, exchanges=exchanges)
            code = repair_result.code
            carry_over_issues = repair_result.extra_issues

        raise RuntimeError("Unexpected workflow termination.")

    def _repair_code(
        self,
        *,
        task: str,
        code: str,
        issues: Sequence[ValidationIssue],
        exchanges: List[AgentExchange],
    ) -> RepairAttemptResult:
        diagnostics = "\n\n".join(f"[{issue.source}]\n{issue.message}" for issue in issues)
        prompt = (
            "Repair the Python program with targeted edits.\n\n"
            f"Original task:\n{task}\n\n"
            f"Current code:\n{code}\n\n"
            f"Diagnostics:\n{diagnostics}\n"
        )
        raw_response = self._ask_agent(self.repair_agent, prompt, exchanges, normalize=False)
        try:
            edits = parse_repair_response(raw_response)
            self._log_repair_edits(edits)
            repaired = apply_repair_edits(code, edits)
        except RepairEditError as exc:
            self._log(f"REPAIR EDIT APPLICATION FAILED: {exc}")
            self._log("Keeping current code and carrying repair failure into the next attempt")
            return RepairAttemptResult(
                code=self._normalize_code(code),
                extra_issues=[ValidationIssue(source="repair_utils", message=str(exc))],
            )
        self._log_block("REPAIRED CODE", repaired)
        return RepairAttemptResult(
            code=self._normalize_code(repaired),
            extra_issues=[],
        )

    def _validate(self, path: Path, validation_steps: List[ValidationStepResult]) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []

        py_compile_command = [sys.executable, "-m", "py_compile", str(path)]
        py_compile_result = subprocess.run(
            py_compile_command,
            capture_output=True,
            text=True,
            check=False,
        )
        validation_steps.append(
            ValidationStepResult(
                source="py_compile",
                command=py_compile_command,
                returncode=py_compile_result.returncode,
                stdout=py_compile_result.stdout,
                stderr=py_compile_result.stderr,
            )
        )
        self._log_command_result(
            label="py_compile",
            command=py_compile_command,
            returncode=py_compile_result.returncode,
            stdout=py_compile_result.stdout,
            stderr=py_compile_result.stderr,
        )
        if py_compile_result.returncode != 0:
            issues.append(
                ValidationIssue(
                    source="py_compile",
                    message=(py_compile_result.stderr or py_compile_result.stdout).strip(),
                )
            )

        ruff_command = self._resolve_ruff_command()
        if ruff_command is None:
            if self.require_ruff:
                raise RuntimeError(
                    "ruff is required for validation but is not installed. "
                    "Install `ruff` or construct `CodingWorkflow(..., require_ruff=False)`."
                )
            self._log("RUFF CHECK SKIPPED: ruff not installed and require_ruff=False")
        else:
            ruff_check_command = [*ruff_command, "check", "--fix", "--select", RUFF_SELECT_RULES, str(path)]
            ruff_result = subprocess.run(
                ruff_check_command,
                capture_output=True,
                text=True,
                check=False,
            )
            validation_steps.append(
                ValidationStepResult(
                    source="ruff",
                    command=ruff_check_command,
                    returncode=ruff_result.returncode,
                    stdout=ruff_result.stdout,
                    stderr=ruff_result.stderr,
                )
            )
            self._log_command_result(
                label="ruff",
                command=ruff_check_command,
                returncode=ruff_result.returncode,
                stdout=ruff_result.stdout,
                stderr=ruff_result.stderr,
            )
            if ruff_result.returncode != 0:
                issues.append(
                    ValidationIssue(
                        source="ruff",
                        message=(ruff_result.stdout or ruff_result.stderr).strip(),
                    )
                )

        return issues

    def _run_code(self, path: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(path)],
            capture_output=True,
            text=True,
            check=False,
        )

    def _resolve_ruff_command(self) -> List[str] | None:
        if which("ruff"):
            return ["ruff"]

        probe = subprocess.run(
            [sys.executable, "-m", "ruff", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return [sys.executable, "-m", "ruff"]

        return None

    def _normalize_code(self, raw: str) -> str:
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        return text + "\n"

    def _format_failure(self, issues: Sequence[ValidationIssue], attempt: int) -> str:
        diagnostic_text = "\n\n".join(f"{issue.source}: {issue.message}" for issue in issues)
        return (
            f"Code generation failed after {attempt} repair attempts.\n\n"
            f"{diagnostic_text}"
        )

    def _ask_agent(
        self,
        agent: Agent,
        prompt: str,
        exchanges: List[AgentExchange],
        *,
        normalize: bool = True,
    ) -> str:
        self._log_agent_exchange_start(agent.name, agent.system_prompt, prompt)
        raw_response = agent.ask(prompt)
        response = self._normalize_code(raw_response) if normalize else raw_response.strip()
        exchange = AgentExchange(
            agent_name=agent.name,
            system_prompt=agent.system_prompt,
            prompt=prompt,
            response=response,
        )
        exchanges.append(exchange)
        self._log_block(f"{agent.name.upper()} RESPONSE", response)
        return response

    def _log_agent_exchange_start(self, agent_name: str, system_prompt: str, prompt: str) -> None:
        self._log(f"AGENT {agent_name.upper()}: sending prompt")
        self._log_block(f"{agent_name.upper()} SYSTEM PROMPT", system_prompt)
        self._log_block(f"{agent_name.upper()} USER PROMPT", prompt)

    def _log_command_result(
        self,
        *,
        label: str,
        command: Sequence[str],
        returncode: int,
        stdout: str,
        stderr: str,
    ) -> None:
        self._log(f"{label.upper()} COMMAND: {' '.join(command)}")
        self._log(f"{label.upper()} RETURNCODE: {returncode}")
        self._log_block(f"{label.upper()} STDOUT", stdout or "<empty>")
        self._log_block(f"{label.upper()} STDERR", stderr or "<empty>")

    def _log_block(self, title: str, body: str) -> None:
        if self.logger is None:
            return
        border = "=" * 24
        self.logger(f"\n{border} {title} {border}\n{body.rstrip() or '<empty>'}\n")

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger(message)

    def _log_repair_edits(self, edits: Sequence[RepairEdit]) -> None:
        for index, edit in enumerate(edits, start=1):
            self._log(f"REPAIR EDIT {index}: {edit.action}")
            self._log_block(f"REPAIR EDIT {index} TARGET", edit.target)
            self._log_block(f"REPAIR EDIT {index} REPLACEMENT", edit.replacement)

    def _execution_message(self, completed: ExecutionResult | subprocess.CompletedProcess[str]) -> str:
        stdout = completed.stdout.strip()
        stderr = completed.stderr.strip()
        return (
            f"Return code: {completed.returncode}\n\n"
            f"STDOUT:\n{stdout or '<empty>'}\n\n"
            f"STDERR:\n{stderr or '<empty>'}"
        )
