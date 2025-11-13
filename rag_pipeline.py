import argparse
import sys

from langchain_google_genai._common import GoogleGenerativeAIError

from config import VECTOR_DB_PATH, COLLECTION_NAME
from document_loaders import ingest_sources, chunk_documents
from models import get_embeddings, get_chat_model
from indexing import build_vector_store
from retrieval import HybridRetriever
from rag_chain import build_rag_chain
from cli import parse_arguments, run_interactive_mode


if __name__ == "__main__":
    documents = ingest_sources()
    pdf_count = sum(1 for doc in documents if doc.metadata.get("source_type") == "pdf")
    audio_count = sum(1 for doc in documents if doc.metadata.get("source_type") == "audio")
    print(
        f"Ingestion complete: {pdf_count} PDF page documents + {audio_count} audio transcript document(s) loaded."
    )

    chunks = chunk_documents(documents)
    print(f"Chunking complete: produced {len(chunks)} chunks from {len(documents)} source document(s).")

    try:
        embeddings = get_embeddings()
        early_parser = argparse.ArgumentParser(add_help=False)
        early_parser.add_argument("--force-rebuild", action="store_true")
        early_args, _ = early_parser.parse_known_args()
        
        vector_store = build_vector_store(
            chunks, 
            embeddings,
            force_rebuild=early_args.force_rebuild
        )
        chat_model = get_chat_model()
        print(
            f"Vector store ready at {VECTOR_DB_PATH} with collection '{COLLECTION_NAME}' "
            f"containing {vector_store._collection.count()} items."
        )
        print("Using hybrid search (vector + BM25) for retrieval.")

        args = parse_arguments()

        metadata_filter = {"access_level": "public"}
        
        retriever = HybridRetriever(
            vector_store, 
            chunks, 
            k=12, 
            vector_weight=0.45, 
            bm25_weight=0.55,
            metadata_filter=metadata_filter
        )
        rag_chain = build_rag_chain(chat_model, retriever)
    
        run_interactive = args.interactive or (args.question is None and sys.stdin.isatty())
        run_interactive_mode(rag_chain)

    except GoogleGenerativeAIError as exc:
        print(
            "Embedding step failed. Please verify your `GOOGLE_API_KEY` has access to the "
            "Generative Language API and try again.\n"
            f"Details: {exc}"
        )
