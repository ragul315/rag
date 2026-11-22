# =========================================================
# IMPORT REQUIRED LIBRARIES
# =========================================================

from langchain_chroma import Chroma  # Import the Chroma class from the langchain_chroma module
from langchain_huggingface import HuggingFaceEmbeddings  # Import the HuggingFaceEmbeddings class from the langchain_huggingface module
from dotenv import load_dotenv  # Import the load_dotenv function from the dotenv module to load environment variables
from langchain_ollama import ChatOllama  # Import the ChatOllama class from the langchain_ollama module
from langchain_core.messages import HumanMessage, SystemMessage  # Import HumanMessage and SystemMessage classes from the langchain_core.messages module
# Load environment variables from .env (not strictly needed here)
load_dotenv()

# =========================================================
# PATH WHERE VECTOR DB IS STORED
# =========================================================

persist_directory = "db/chroma_db"  # Define the path where the vector database is stored
# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

embedding_model = HuggingFaceEmbeddings(

    # Pretrained sentence transformer model
    model_name=(
        "sentence-transformers/"
        "all-MiniLM-L6-v2"
    ),

    # IMPORTANT:
    # Installed torch is CPU-only, so use "cpu".
    # For GPU, install a CUDA build of torch and change to "cuda"
    model_kwargs={
        "device": "cpu"
    }
)


# =========================================================
# LOAD EXISTING CHROMA VECTOR DATABASE
# =========================================================

db = Chroma(

    # Path where embeddings were saved
    persist_directory=persist_directory,

    # Same embedding model used during creation
    embedding_function=embedding_model,

    # Similarity metric used internally
    collection_metadata={
        "hnsw:space": "cosine"
    }
)


# =========================================================
# USER QUERY (WHAT YOU WANT TO SEARCH)
# =========================================================

query = (
    "when the first operational Dragon spacecraft was launched"
)


# =========================================================
# CREATE RETRIEVER FROM VECTOR DB
# =========================================================
# retriever=db.as_retriever(
#     search_kwargs={"k":3}
# )

retriever = db.as_retriever(

    # Type of search:
    # - similarity_score_threshold = filters weak matches
    search_type="similarity_score_threshold",

    search_kwargs={

        # Number of top results to return
        "k": 5,

        # Minimum similarity score required
        # (higher = stricter matching)
        "score_threshold": 0.3
    }
)


# =========================================================
# RUN SIMILARITY SEARCH
# =========================================================

# This converts your query into embeddings
# then finds most similar chunks in vector DB
relevant_docs = retriever.invoke(query)


# =========================================================
# PRINT RESULTS
# =========================================================

print(f"\nUser Query: {query}")

print("\n----- Retrieved Context -----\n")

# Loop through retrieved documents
for i, doc in enumerate(relevant_docs, 1):

    print(f"Document {i}:\n")

    # Show actual chunk content
    print(doc.page_content)

    print("-" * 50)

# =========================================================
# BUILD RAG PROMPT (COMBINED INPUT)
# =========================================================

combined_input = f"""
You are a strict RAG assistant.

Rules:
- Use ONLY provided context
- If answer is missing, say "I don't know from the documents"

QUESTION:
{query}

CONTEXT:
{chr(10).join([doc.page_content for doc in relevant_docs])}
"""


# =========================================================
# LOAD LOCAL OLLAMA MODEL (Qwen2.5 Coder)
# =========================================================




# Using your local model (NO API KEY REQUIRED)
model = ChatOllama(model="gemma4")


# =========================================================
# CREATE MESSAGE FORMAT
# =========================================================

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_input)
]

print(messages)

# =========================================================
# RUN MODEL
# =========================================================

result = model.invoke(messages)


# =========================================================
# PRINT RESPONSE
# =========================================================

print("----- RESPONSE -----")
print(result.content)
