import os

# Load text files
from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader
)

# ORIGINAL splitter (kept as requested)
from langchain_text_splitters import CharacterTextSplitter

# UPDATED import (fixes deprecation warning)
from langchain_huggingface import HuggingFaceEmbeddings

# Vector database
from langchain_chroma import Chroma


# =========================================================
# LOAD DOCUMENTS
# =========================================================

def load_documents(doc_path="docs"):

    print("\nLoading documents...")

    # Check if folder exists
    if not os.path.exists(doc_path):

        raise FileNotFoundError(
            "The directory cannot be found"
        )

    # Load all .txt files
    loader = DirectoryLoader(
        path=doc_path,
        glob="*.txt",
        loader_cls=TextLoader,
        # Files are UTF-8; Windows defaults to cp1252 and fails on some bytes
        loader_kwargs={"encoding": "utf-8"}
    )

    # Read documents
    documents = loader.load()

    # Check empty folder
    if len(documents) == 0:

        raise FileNotFoundError(
            "No text files found"
        )

    print(f"\nLoaded {len(documents)} documents")

    # Show first 2 documents
    for i, doc in enumerate(documents[:2]):

        print(f"\nDocument {i+1}")

        print(f"Source: {doc.metadata['source']}")

        print(
            f"Content Length: "
            f"{len(doc.page_content)} characters"
        )

        print(
            f"Preview: "
            f"{doc.page_content[:100]}"
        )

    return documents


# =========================================================
# SPLIT DOCUMENTS
# =========================================================

def split_documents(
    documents,
    chunk_size=800,
    chunk_overlap=0
):

    print("\nSplitting documents...")

    # ORIGINAL splitter
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    # Create chunks
    chunks = text_splitter.split_documents(documents)

    print(f"\nCreated {len(chunks)} chunks")

    # Preview chunks
    for i, chunk in enumerate(chunks[:3]):

        print(f"\n--- Chunk {i+1} ---")

        print(
            f"Source: "
            f"{chunk.metadata['source']}"
        )

        print(
            f"Length: "
            f"{len(chunk.page_content)} characters"
        )

        print("\nContent Preview:")

        print(chunk.page_content[:200])

        print("-" * 50)

    return chunks


# =========================================================
# CREATE VECTOR DATABASE
# =========================================================

def create_vector_store(
    chunks,
    persist_directory="db/chroma_db"
):

    print("\nLoading embedding model...")

    # CPU-only embedding model
    embedding_model = HuggingFaceEmbeddings(
        model_name=(
            "sentence-transformers/"
            "all-MiniLM-L6-v2"
        ),

        # Installed torch is CPU-only, so use "cpu"
        model_kwargs={
            "device": "cpu"
        }
    )

    print("\nCreating vector database...")

    # Store embeddings
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={
            "hnsw:space": "cosine"
        }
    )

    print("\nVector store created successfully!")

    return vectorstore


# =========================================================
# MAIN FUNCTION
# =========================================================

def main():

    print("=" * 50)
    print("RAG INGESTION PIPELINE")
    print("=" * 50)

    # STEP 1
    documents = load_documents()

    # STEP 2
    chunks = split_documents(documents)

    # # STEP 3
    vectorstore = create_vector_store(chunks)

    print("\nRAG pipeline completed successfully!")


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    main()