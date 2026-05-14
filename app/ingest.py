import os
import shutil
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


CHROMA_PATH = "chroma_db"
DATA_PATH = "data"

def load_documents(data_path:str)->list:
    """Load all .txt and .pdf files from the data directory."""
    documents = []
    for filename in os.listdir(data_path):
        file_path = os.path.join(data_path, filename)
        if filename.endswith('.txt'):
            loader = TextLoader(file_path)
            documents.extend(loader.load())
        elif filename.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
    print(f"Loaded {len(documents)} documents.")
    return documents

def split_documents(documents:list, chunk_size:int=500, chunk_overlap:int=50)->list:
    """Split documents into smaller overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,
                                               chunk_overlap=chunk_overlap,
                                               length_function=len,
                                               separators=["\n\n", "\n", " ", ""]
                                               )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")
    return chunks

## Embed chunks and persist to ChromaDB
def create_vector_store(chunks: list) -> Chroma:
    """Embed chunks and persist to ChromaDB — with progress output."""
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)
        print(f"  Removed existing ChromaDB at {CHROMA_PATH}")

    print(f"  Embedding {len(chunks)} chunks — this takes 3-8 min on first run...")

    # Embed in small batches so you can see progress
    batch_size = 5
    db = None
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        end = min(i + batch_size, len(chunks))
        print(f"  [{end}/{len(chunks)}] embedding chunks...", flush=True)

        if db is None:
            db = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=CHROMA_PATH,
            )
        else:
            db.add_documents(batch)

    print(f"  Vector store saved to {CHROMA_PATH}/")
    return db

def main():
    print("\n===Ingestion Pipeline Started===")
    print("Step 1: Loading documents...")
    documents = load_documents(DATA_PATH)
    print("Step 2: Splitting documents...")
    chunks = split_documents(documents)
    print("Step 3: Creating embeddings and storing in ChromaDB...")
    db=create_vector_store(chunks)

    print(f"\nIngestion complete! {len(chunks)} chunks stored in ChromaDB at '{CHROMA_PATH}/'.")


if __name__ == "__main__":
    main()