from __future__ import annotations

import argparse
from pathlib import Path

from ollama_client import OllamaLLMClient

from .coding_workflow import CodingWorkflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate, repair, validate, and run Python code.")
    parser.add_argument("task", help="Natural-language coding task for the model.")
    parser.add_argument(
        "--output",
        default="generated_code.py",
        help="Path where the generated Python file will be written.",
    )
    parser.add_argument("--model", default="gemma3:4b", help="Ollama model name.")
    parser.add_argument("--base-url", default="http://localhost:11434", help="Ollama base URL.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Request timeout in seconds.")
    parser.add_argument("--max-repairs", type=int, default=5, help="Maximum number of repair attempts.")
    parser.add_argument(
        "--skip-ruff",
        action="store_true",
        help="Disable ruff validation if you intentionally want py_compile only.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    client = OllamaLLMClient(
        model=args.model,
        base_url=args.base_url,
        timeout=args.timeout,
    )
    workflow = CodingWorkflow(
        client,
        max_repairs=args.max_repairs,
        require_ruff=not args.skip_ruff,
        logger=print,
    )
    result = workflow.generate_and_run(args.task, Path(args.output))

    return result.execution_returncode


if __name__ == "__main__":
    raise SystemExit(main())
