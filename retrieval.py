import re
from typing import Any, Dict, List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"(\w+)'s", r"\1s \1", text)
    text = re.sub(r"'", ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = [t for t in text.split() if t]
    return tokens


def _expand_query(query: str) -> str:
    query_lower = query.lower()
    expansions = []
    
    expansions.append(query)
    
    if "production" in query_lower and ("do" in query_lower or "best" in query_lower):
        if "best practices" not in query_lower:
            expansions.append(query.replace("Do's", "best practices").replace("do's", "best practices"))
        if "do's" in query_lower or "dos" in query_lower:
            expansions.append(query.replace("Do's", "recommendations").replace("do's", "recommendations"))
    
    if "rag" in query_lower and "retrieval" not in query_lower:
        expansions.append(query.replace("RAG", "retrieval augmented generation").replace("rag", "retrieval augmented generation"))
    
    expanded = " ".join(expansions)
    return expanded


def _apply_metadata_filter(doc: Document, filter_dict: Dict[str, Any]) -> bool:
    if not filter_dict:
        return True
    
    doc_metadata = doc.metadata
    for key, value in filter_dict.items():
        if key not in doc_metadata:
            return False
        if doc_metadata[key] != value:
            return False
    return True


class HybridRetriever(BaseRetriever):
    def __init__(
        self,
        vector_store: Chroma,
        documents: List[Document],
        k: int = 4,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self._vector_store = vector_store
        self._documents = documents
        self._k = k
        self._vector_weight = vector_weight
        self._bm25_weight = bm25_weight
        self._metadata_filter = metadata_filter or {}
        
        tokenized_docs = [_tokenize(doc.page_content) for doc in documents]
        self._bm25 = BM25Okapi(tokenized_docs)
        
        def _doc_key(doc: Document) -> str:
            content_preview = doc.page_content[:100] if doc.page_content else ""
            metadata_str = str(sorted(doc.metadata.items()))
            return f"{content_preview}|{metadata_str}"
        
        self._doc_key_func = _doc_key
        self._doc_key_to_doc = {_doc_key(doc): doc for doc in documents}
        
        search_kwargs = {"k": k * 2}
        if self._metadata_filter:
            search_kwargs["filter"] = self._metadata_filter
        self._vector_retriever = vector_store.as_retriever(search_kwargs=search_kwargs)
    
    def _get_relevant_documents(self, query: str) -> List[Document]:
        expanded_query = _expand_query(query)
        
        vector_docs = self._vector_retriever.invoke(query)
        
        if self._metadata_filter:
            vector_docs = [doc for doc in vector_docs if _apply_metadata_filter(doc, self._metadata_filter)]
        
        tokenized_query = _tokenize(expanded_query)
        bm25_scores = self._bm25.get_scores(tokenized_query)
        
        bm25_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:self._k * 2]
        bm25_docs = [self._documents[i] for i in bm25_indices if bm25_scores[i] > 0]
        
        if self._metadata_filter:
            bm25_docs = [doc for doc in bm25_docs if _apply_metadata_filter(doc, self._metadata_filter)]
        
        vector_doc_map = {}
        for vec_doc in vector_docs:
            vec_key = self._doc_key_func(vec_doc)
            vector_doc_map[vec_key] = self._doc_key_to_doc.get(vec_key, vec_doc)
        
        doc_scores = {}
        
        for rank, vec_doc in enumerate(vector_docs, start=1):
            key = self._doc_key_func(vec_doc)
            doc = vector_doc_map.get(key, vec_doc)
            if key not in doc_scores:
                doc_scores[key] = {"doc": doc, "score": 0.0}
            doc_scores[key]["score"] += self._vector_weight / (60 + rank)
        
        for rank, doc in enumerate(bm25_docs, start=1):
            key = self._doc_key_func(doc)
            if key not in doc_scores:
                doc_scores[key] = {"doc": doc, "score": 0.0}
            doc_scores[key]["score"] += self._bm25_weight / (60 + rank)
        
        sorted_docs = sorted(
            doc_scores.values(),
            key=lambda x: x["score"],
            reverse=True
        )[:self._k]
        
        return [item["doc"] for item in sorted_docs]


def build_retriever(
    vector_store: Chroma,
    documents: Optional[List[Document]] = None,
    k: int = 4,
    use_hybrid: bool = True,
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> BaseRetriever:
    if use_hybrid:
        if documents is None:
            raise ValueError("documents parameter is required for hybrid search")
        return HybridRetriever(
            vector_store, 
            documents, 
            k=k,
            metadata_filter=metadata_filter
        )
    else:
        search_kwargs = {"k": k}
        if metadata_filter:
            search_kwargs["filter"] = metadata_filter
        return vector_store.as_retriever(search_kwargs=search_kwargs)

