import argparse
import json
import sys
from typing import Any, Dict, Optional

from langchain_google_genai._common import GoogleGenerativeAIError

from rag_chain import answer_question


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG Pipeline - Ask questions about the presentation and audio transcript."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to ask about the documents. If not provided, will run in interactive mode.",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run in interactive mode, allowing multiple questions.",
    )

    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force a complete rebuild of the vector store index (ignores incremental updates).",
    )
    return parser.parse_args()


def parse_metadata_filter(filter_str: Optional[str]) -> Optional[Dict[str, Any]]:
    if not filter_str:
        return None
    
    try:
        metadata_filter = json.loads(filter_str)
        if not isinstance(metadata_filter, dict):
            raise ValueError("Filter must be a JSON object/dictionary")
        print(f"Applying metadata filter: {metadata_filter}")
        return metadata_filter
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in --filter argument: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)


def run_interactive_mode(rag_chain) -> None:
    print("Enter questions about the presentation and audio transcript.")
    print("Type 'exit' or 'quit' to stop.\n")
    
    while True:
        try:
            question = input("Question: ").strip()
            if not question or question.lower() in ("exit", "quit", "q"):
                print("Goodbye!")
                break
            
            try:
                response = answer_question(question, rag_chain)
                print("\nAnswer:", response.get("answer"))
                print()
            except (GoogleGenerativeAIError, Exception) as exc:
                print(f"\nError: {exc}\n")
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break