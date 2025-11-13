"""Vector store indexing and change detection."""
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import VECTOR_DB_PATH, COLLECTION_NAME, INDEX_MANIFEST_PATH


def _compute_file_hash(file_path: Path) -> str:
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def _load_index_manifest(manifest_path: Path) -> Dict[str, Any]:
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_index_manifest(manifest_path: Path, manifest: Dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def _get_document_source_key(doc: Document) -> str:
    source_path = doc.metadata.get("source_path") or doc.metadata.get("source") or ""
    source_type = doc.metadata.get("source_type", "unknown")
    page_number = doc.metadata.get("page_number")
    chunk_index = doc.metadata.get("chunk_index")
    
    if source_type == "pdf" and page_number:
        return f"{source_path}:page_{page_number}"
    elif source_type == "audio":
        return f"{source_path}:audio"
    elif chunk_index is not None:
        return f"{source_path}:chunk_{chunk_index}"
    else:
        return f"{source_path}:{source_type}"


def _detect_changed_sources(
    documents: List[Document],
    manifest: Dict[str, Any],
) -> tuple[List[Document], List[str]]:

    changed_docs = []
    sources_to_remove = []
    current_hashes = {}
    
    # Compute file hashes for all unique source files
    for doc in documents:
        # Handle both "source_path" (PDF) and "source" (audio) metadata
        source_path = doc.metadata.get("source_path") or doc.metadata.get("source")
        if source_path and Path(source_path).exists():
            if source_path not in current_hashes:
                current_hashes[source_path] = _compute_file_hash(Path(source_path))
    
    # Check each document against the manifest
    for doc in documents:
        source_key = _get_document_source_key(doc)
        # Handle both "source_path" (PDF) and "source" (audio) metadata
        source_path = doc.metadata.get("source_path") or doc.metadata.get("source")
        
        if not source_path or not Path(source_path).exists():
            changed_docs.append(doc)
            sources_to_remove.append(source_key)
            continue
        
        file_hash = current_hashes.get(source_path)
        manifest_entry = manifest.get(source_key, {})
        stored_hash = manifest_entry.get("file_hash")
        
        if stored_hash != file_hash:
            changed_docs.append(doc)
            sources_to_remove.append(source_key)
    
    return changed_docs, sources_to_remove


def build_vector_store(
    documents: List[Document],
    embeddings: Embeddings,
    persist_directory: Path = VECTOR_DB_PATH,
    collection_name: str = COLLECTION_NAME,
    manifest_path: Path = INDEX_MANIFEST_PATH,
    force_rebuild: bool = False,
) -> Chroma:
    chroma_client_settings = Settings(is_persistent=True, persist_directory=str(persist_directory))
    
    def _sanitize_metadata(metadata: dict) -> dict:
        sanitized = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        return sanitized

    manifest = _load_index_manifest(manifest_path) if not force_rebuild else {}
    
    if force_rebuild or not persist_directory.exists():
        if persist_directory.exists():
            shutil.rmtree(persist_directory)
        persist_directory.mkdir(parents=True, exist_ok=True)
        vector_store = None
        manifest = {}
    else:
        try:
            vector_store = Chroma(
                persist_directory=str(persist_directory),
                embedding_function=embeddings,
                collection_name=collection_name,
                client_settings=chroma_client_settings,
            )
        except Exception:
            if persist_directory.exists():
                shutil.rmtree(persist_directory)
            persist_directory.mkdir(parents=True, exist_ok=True)
            vector_store = None
            manifest = {}
    
    if vector_store is None:
        changed_docs = documents
        sources_to_remove = []
        print("Building vector store from scratch...")
    else:
        changed_docs, sources_to_remove = _detect_changed_sources(documents, manifest)
        if changed_docs:
            print(f"Detected {len(changed_docs)} changed documents. Re-indexing...")
        else:
            print("No document changes detected. Using existing index.")
    
    if vector_store and sources_to_remove:
        try:
            existing_docs = vector_store.get()
            ids_to_delete = []
            
            for i, doc_id in enumerate(existing_docs.get("ids", [])):
                metadata = existing_docs.get("metadatas", [{}])[i] if existing_docs.get("metadatas") else {}
                source_key = _get_document_source_key(
                    Document(page_content="", metadata=metadata)
                )
                if source_key in sources_to_remove:
                    ids_to_delete.append(doc_id)
            
            if ids_to_delete:
                vector_store.delete(ids=ids_to_delete)
                print(f"Removed {len(ids_to_delete)} outdated documents from index.")
        except Exception as e:
            print(f"Warning: Could not remove old documents: {e}. Continuing with re-indexing...")
    
    if changed_docs:
        sanitized_documents = []
        for doc in changed_docs:
            doc.metadata = _sanitize_metadata(doc.metadata)
            sanitized_documents.append(doc)
        
        if vector_store is None:
            vector_store = Chroma.from_documents(
                documents=sanitized_documents,
                embedding=embeddings,
                collection_name=collection_name,
                client_settings=chroma_client_settings,
                persist_directory=str(persist_directory),
            )
        else:
            vector_store.add_documents(sanitized_documents)
        
        current_hashes = {}
        for doc in changed_docs:
            # Handle both "source_path" (PDF) and "source" (audio) metadata
            source_path = doc.metadata.get("source_path") or doc.metadata.get("source")
            if source_path and Path(source_path).exists():
                if source_path not in current_hashes:
                    current_hashes[source_path] = _compute_file_hash(Path(source_path))
        
        for doc in changed_docs:
            source_key = _get_document_source_key(doc)
            # Handle both "source_path" (PDF) and "source" (audio) metadata
            source_path = doc.metadata.get("source_path") or doc.metadata.get("source")
            file_hash = current_hashes.get(source_path, "") if source_path else ""
            
            manifest[source_key] = {
                "file_hash": file_hash,
                "source_path": source_path,
                "source_type": doc.metadata.get("source_type"),
                "indexed_at": str(Path(source_path).stat().st_mtime) if source_path and Path(source_path).exists() else "",
            }
        
        _save_index_manifest(manifest_path, manifest)
        print(f"Indexed {len(changed_docs)} documents.")
    
    return vector_store

