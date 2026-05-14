from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

CHROMA_PATH = "chroma_db"

def get_retriever(k:int=4):
    """Load persisted ChromaDB and return a retriever.
    k = number of chunks to retrieve per query."""
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": k})
    return retriever