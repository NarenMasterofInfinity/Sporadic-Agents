from __future__ import annotations

import argparse
from pathlib import Path

from ollama_client import OllamaLLMClient

from .pipeline import RepairMode, TableFixer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Repair structural CSV table extraction errors.")
    parser.add_argument("csv_path", help="Input CSV containing one extracted table.")
    parser.add_argument("--headers", help="Comma-separated sanitized headers. If omitted, headers are detected.")
    parser.add_argument("--output-dir", default="table_fixer_output", help="Directory for repaired.csv and reports.")
    parser.add_argument("--mode", choices=[mode.value for mode in RepairMode], default=RepairMode.STRONGER.value)
    parser.add_argument("--no-llm", action="store_true", help="Disable Ollama resolver and use deterministic decisions only.")
    parser.add_argument("--model", default="gemma3:4b", help="Ollama model name.")
    parser.add_argument("--base-url", default="http://localhost:11434", help="Ollama base URL.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Ollama timeout in seconds.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    headers = [header.strip() for header in args.headers.split(",")] if args.headers else None
    client = None if args.no_llm else OllamaLLMClient(model=args.model, base_url=args.base_url, timeout=args.timeout)
    fixer = TableFixer(mode=args.mode, llm_client=client, use_llm=not args.no_llm)
    result = fixer.fix_file(Path(args.csv_path), headers=headers, output_dir=Path(args.output_dir))
    for label, path in result.output_paths.items():
        print(f"{label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
