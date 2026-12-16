"""Membuat objek Chroma dan Gemini. Dipisah agar modul lain bisa dites tanpa internet."""
import os

from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from .asisten import AsistenRag
from .config import CHAT_MODEL, CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL
from .exceptions import ApiKeyError, VectorStoreKosongError
from .llm import GeminiLLM


def buat_vectorstore(api_key):
    if not api_key:
        raise ApiKeyError()
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=api_key)
    return Chroma(collection_name=COLLECTION_NAME, embedding_function=embeddings,
                  persist_directory=CHROMA_DIR)


def buat_asisten(api_key):
    vectorstore = buat_vectorstore(api_key)
    if not os.path.isdir(CHROMA_DIR) or vectorstore._collection.count() == 0:
        raise VectorStoreKosongError(CHROMA_DIR)
    chat_model = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2, google_api_key=api_key)
    return AsistenRag(vectorstore, GeminiLLM(chat_model, 4, 5))
