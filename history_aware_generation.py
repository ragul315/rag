from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

# =========================================================
# VECTOR DATABASE
# =========================================================

persist_directory = "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",

    # SAFE FOR WSL (IMPORTANT FIX)
    model_kwargs={"device": "cpu"}
)

db = Chroma(
    persist_directory=persist_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

# =========================================================
# LOCAL LLM (OLLAMA)
# =========================================================

model = ChatOllama(model="qwen2.5-coder:7b")

chat_history = []

# =========================================================
# CHAT FUNCTION
# =========================================================

def ask_question(user_question):

    print(f"\nQuestion: {user_question}")

    # ----------------------------
    # STEP 1: REWRITE QUESTION
    # ----------------------------
    if chat_history:

        messages = [
            SystemMessage(
                content="Rewrite the user's question into a standalone question for document retrieval."
            )
        ] + chat_history + [
            HumanMessage(content=f"New question: {user_question}")
        ]

        result = model.invoke(messages)
        search_question = result.content.strip()

        print(f"Search Query: {search_question}")

    else:
        search_question = user_question

    # ----------------------------
    # STEP 2: RETRIEVE DOCS
    # ----------------------------
    retriever = db.as_retriever(search_kwargs={"k": 10})
    docs = retriever.invoke(search_question)

    print(f"\nFound {len(docs)} documents")

    if not docs:
        print("No relevant documents found.")

    for i, doc in enumerate(docs, 1):
        print(f"\nDoc {i}:")
        print(doc.page_content[:200])

    # ----------------------------
    # STEP 3: BUILD CONTEXT
    # ----------------------------
    context = "\n".join([doc.page_content for doc in docs])

    combined_input = f"""
        You are a strict RAG assistant.

        Rules:
        - Use ONLY provided context
        - If answer is missing, say "I don't know from the documents"

        QUESTION:
        {search_question}

        CONTEXT:
        {context}
        """

    # ----------------------------
    # STEP 4: GENERATE ANSWER
    # ----------------------------
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=combined_input)
    ]

    result = model.invoke(messages)
    answer = result.content

    # ----------------------------
    # STEP 5: SAVE MEMORY
    # ----------------------------
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))

    print(f"\nAnswer:\n{answer}")

    return answer


# =========================================================
# CHAT LOOP
# =========================================================

def start_chat():

    print("RAG Chat Started (type 'quit' to exit)")

    while True:
        question = input("\nYour question: ")

        if question.lower() == "quit":
            print("Bye 👋")
            break

        ask_question(question)


if __name__ == "__main__":
    start_chat()