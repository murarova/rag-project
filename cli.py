import argparse

from langchain_google_genai._common import GoogleGenerativeAIError

from rag_chain import answer_question


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG Pipeline - Interactive question-answering about the presentation and audio transcript."
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force a complete rebuild of the vector store index (ignores incremental updates).",
    )
    return parser.parse_args()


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