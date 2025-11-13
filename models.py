import os

from langchain_core.embeddings import Embeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from config import GOOGLE_CHAT_MODEL


def get_embeddings(model_name: str = "models/text-embedding-004") -> Embeddings:
    try:
        api_key = os.environ["GOOGLE_API_KEY"]
    except KeyError as exc:
        raise EnvironmentError("GOOGLE_API_KEY environment variable is not set.") from exc
    return GoogleGenerativeAIEmbeddings(model=model_name, google_api_key=api_key)


def get_chat_model(
    model_name: str = GOOGLE_CHAT_MODEL,
    temperature: float = 0.2,
) -> ChatGoogleGenerativeAI:
    try:
        api_key = os.environ["GOOGLE_API_KEY"]
    except KeyError as exc:
        raise EnvironmentError("GOOGLE_API_KEY environment variable is not set.") from exc
    model_name = os.environ.get("GOOGLE_CHAT_MODEL", model_name)

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
    )

