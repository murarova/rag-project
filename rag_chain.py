
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


def build_rag_chain(chat_model: ChatGoogleGenerativeAI, retriever) -> callable:
    prompt = ChatPromptTemplate.from_messages(
        [
                (
                    "system",
                    (
                        "You are a helpful assistant answering questions about a presentation and its audio transcript. "
                        "Use the provided context to craft concise, factual answers. "
                        "If the context is insufficient, say you do not know. "
                        "Always cite the source using the simplified source information (e.g., 'Source: Audio Transcript' or 'Source: Presentation, Page X')."
                    ),
                ),
            ("human", "Question: {input}\n\nContext:\n{context}"),
        ]
    )

    document_chain = create_stuff_documents_chain(chat_model, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    return retrieval_chain


def answer_question(question: str, rag_chain) -> dict:
    return rag_chain.invoke({"input": question})

