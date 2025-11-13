
import json
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import whisper

from config import PDF_PATH, AUDIO_PATH, TRANSCRIPT_CACHE_PATH


def load_pdf_documents(pdf_path: Path = PDF_PATH) -> List[Document]:
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    for page_number, doc in enumerate(docs, start=1):
        doc.metadata["source_type"] = "pdf"
        doc.metadata["page_number"] = page_number
        doc.metadata["source_path"] = str(pdf_path)
        doc.metadata["source_display"] = f"Presentation, Page {page_number}"
    return docs


def transcribe_audio_to_document(
    audio_path: Path = AUDIO_PATH,
    model_name: str = "base",
    cache_path: Path = TRANSCRIPT_CACHE_PATH,
    force_recompute: bool = False,
) -> List[Document]:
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
        "source_display": "Audio Transcript",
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
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunked_docs = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunked_docs):
        chunk.metadata.setdefault("chunk_index", idx)
        chunk.metadata.setdefault("source_type", chunk.metadata.get("source_type", "unknown"))
        chunk.metadata.setdefault("access_level", "public")
        # Ensure source_display is set for all chunks
        if "source_display" not in chunk.metadata:
            source_type = chunk.metadata.get("source_type", "unknown")
            if source_type == "audio":
                chunk.metadata["source_display"] = "Audio Transcript"
            elif source_type == "pdf":
                page_number = chunk.metadata.get("page_number")
                if page_number:
                    chunk.metadata["source_display"] = f"Presentation, Page {page_number}"
                else:
                    chunk.metadata["source_display"] = "Presentation"
            else:
                chunk.metadata["source_display"] = "Unknown Source"
    return chunked_docs

