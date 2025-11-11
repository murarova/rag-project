"""
Simple RAG pipeline script built with LangChain + Gemini + Chroma.

This file keeps the entire workflow—data ingestion, chunking, embedding,
retrieval, and generation—in one place as requested.

Current step: data ingestion (PDF loading + audio transcription).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import List, Optional

import whisper
from chromadb.config import Settings
from dotenv import load_dotenv
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
PDF_PATH = ASSETS_DIR / "presentation.pdf"
AUDIO_PATH = ASSETS_DIR / "audio.mp3"
TRANSCRIPT_CACHE_PATH = ASSETS_DIR / "audio_transcript.json"
VECTOR_DB_PATH = Path(__file__).resolve().parent / "vectorstore"
COLLECTION_NAME = "rag_docs"
GOOGLE_CHAT_MODEL="models/gemini-2.5-flash"

# Load environment variables (GOOGLE_API_KEY, etc.).
load_dotenv()

def load_pdf_documents(pdf_path: Path) -> List[Document]:
    """
    Load PDF contents into LangChain Documents with per-page metadata.

    Returns one Document per page with metadata containing source path and page number.
    """
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    for page_number, doc in enumerate(docs, start=1):
        doc.metadata["source_type"] = "pdf"
        doc.metadata["page_number"] = page_number
        doc.metadata["source_path"] = str(pdf_path)
    return docs


def transcribe_audio_to_document(
    audio_path: Path,
    model_name: str = "base",
    cache_path: Optional[Path] = TRANSCRIPT_CACHE_PATH,
    force_recompute: bool = False,
) -> List[Document]:
    """
    Transcribe an audio file with Whisper and return a single Document.

    Whisper outputs a dict containing the full text plus optional segments. To keep
    things simple we store the concatenated transcript while retaining basic metadata.
    """
    transcription_data = None
    if not force_recompute and cache_path and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            transcription_data = json.load(f)
    else:
        model = whisper.load_model(model_name)
        transcription = model.transcribe(str(audio_path), fp16=False)
        transcription_data = {
            "text": transcription.get("text", "").strip(),
            "segments": [
                {
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                    "text": seg.get("text", "").strip(),
                }
                for seg in transcription.get("segments", []) or []
            ],
            "model_name": model_name,
        }
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("w", encoding="utf-8") as f:
                json.dump(transcription_data, f, ensure_ascii=False, indent=2)

    transcript_text = transcription_data.get("text", "").strip()
    segments = transcription_data.get("segments") or []

    metadata = {
        "source": str(audio_path),
        "source_type": "audio",
        "whisper_model": transcription_data.get("model_name", model_name),
    }

    if segments:
        metadata["segment_count"] = len(segments)
        metadata["segment_preview"] = segments[0].get("text") if segments else None
    if cache_path:
        metadata["transcript_cache_path"] = str(cache_path)

    return [Document(page_content=transcript_text, metadata=metadata)]


def ingest_sources(
    pdf_path: Path = PDF_PATH,
    audio_path: Path = AUDIO_PATH,
    *,
    force_audio_recompute: bool = False,
) -> List[Document]:
    """
    Load all available sources (PDF + audio transcription) into a unified list of Documents.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found at {audio_path}")

    pdf_docs = load_pdf_documents(pdf_path)
    audio_docs = transcribe_audio_to_document(audio_path, force_recompute=force_audio_recompute)

    return pdf_docs + audio_docs


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Split documents into semantically meaningful chunks suitable for embedding.

    Uses RecursiveCharacterTextSplitter to respect paragraph and sentence boundaries where possible.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunked_docs = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunked_docs):
        chunk.metadata.setdefault("chunk_index", idx)
        chunk.metadata.setdefault("source_type", chunk.metadata.get("source_type", "unknown"))

    return chunked_docs


def get_embeddings(model_name: str = "models/text-embedding-004", api_key: Optional[str] = None) -> Embeddings:
    """
    Initialize Google Gemini embeddings via LangChain.
    """
    api_key = api_key or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY environment variable is not set.")
    return GoogleGenerativeAIEmbeddings(model=model_name, google_api_key=api_key)


def build_vector_store(
    documents: List[Document],
    embeddings: Embeddings,
    persist_directory: Path = VECTOR_DB_PATH,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """
    Embed documents and persist them in a Chroma vector store.
    """
    if persist_directory.exists():
        shutil.rmtree(persist_directory)
    persist_directory.mkdir(parents=True, exist_ok=True)
    chroma_client_settings = Settings(is_persistent=True, persist_directory=str(persist_directory))
    def _sanitize_metadata(metadata: dict) -> dict:
        sanitized = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        return sanitized

    sanitized_documents = []
    for doc in documents:
        doc.metadata = _sanitize_metadata(doc.metadata)
        sanitized_documents.append(doc)

    vector_store = Chroma.from_documents(
        documents=sanitized_documents,
        embedding=embeddings,
        collection_name=collection_name,
        client_settings=chroma_client_settings,
        persist_directory=str(persist_directory),
    )
    return vector_store


def get_chat_model(
    model_name: str = GOOGLE_CHAT_MODEL,
    api_key: Optional[str] = None,
    temperature: float = 0.2,
) -> ChatGoogleGenerativeAI:
    """
    Initialize Google Gemini chat model via LangChain for generation.
    """
    api_key = api_key or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY environment variable is not set.")
    model_name = os.environ.get("GOOGLE_CHAT_MODEL", model_name)

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
    )


def build_retriever(vector_store: Chroma, k: int = 4):
    """
    Configure a similarity retriever from the Chroma vector store.
    """
    return vector_store.as_retriever(search_kwargs={"k": k})


def build_rag_chain(chat_model: ChatGoogleGenerativeAI, retriever) -> callable:
    """
    Compose a retrieval-augmented generation chain using the provided LLM and retriever.
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a helpful assistant answering questions about a presentation and its audio transcript. "
                    "Use the provided context to craft concise, factual answers. "
                    "If the context is insufficient, say you do not know. "
                    "Always cite the origin using available metadata such as page numbers or source paths."
                ),
            ),
            ("human", "Question: {input}\n\nContext:\n{context}"),
        ]
    )

    document_chain = create_stuff_documents_chain(chat_model, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    return retrieval_chain


def answer_question(question: str, rag_chain) -> dict:
    """
    Execute the RAG chain for a single question, returning the model's answer and retrieved context.
    """
    return rag_chain.invoke({"input": question})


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
        vector_store = build_vector_store(chunks, embeddings)
        retriever = build_retriever(vector_store)
        chat_model = get_chat_model()
        rag_chain = build_rag_chain(chat_model, retriever)
        print(
            f"Vector store ready at {VECTOR_DB_PATH} with collection '{COLLECTION_NAME}' "
            f"containing {vector_store._collection.count()} items."
        )
        example_question = "What topics does the presentation cover in the second section?"
        try:
            response = answer_question(example_question, rag_chain)
            print("\nSample question:", example_question)
            print("Answer:", response.get("answer"))
            if "context" in response:
                print(f"Retrieved {len(response['context'])} context document(s).")
        except (GoogleGenerativeAIError, Exception) as exc:
            print(
                "Generation step failed. Verify the chat model name and your API key permissions, then try again.\n"
                f"Details: {exc}"
            )
    except GoogleGenerativeAIError as exc:
        print(
            "Embedding step failed. Please verify your `GOOGLE_API_KEY` has access to the "
            "Generative Language API and try again.\n"
            f"Details: {exc}"
        )

