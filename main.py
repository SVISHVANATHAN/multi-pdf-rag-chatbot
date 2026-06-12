import os
import glob
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

# ==========================================
# Load Environment Variables
# ==========================================

load_dotenv()

# ==========================================
# Gemini LLM
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# ==========================================
# Paths
# ==========================================

DB_PATH = "faiss_local_index"
PDF_FOLDER = "pdfs"

# ==========================================
# Find PDFs
# ==========================================

pdf_files = glob.glob(f"{PDF_FOLDER}/*.pdf")

if not pdf_files:
    print("No PDF files found in the 'pdfs' folder.")
    exit()

print("\nPDF Files Found:")

for pdf in pdf_files:
    print(f"- {pdf}")

# ==========================================
# Embeddings
# ==========================================

print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ==========================================
# Create or Load FAISS Database
# ==========================================

if not os.path.exists(DB_PATH):

    print("\nNo FAISS database found.")
    print("Creating a new database from all PDFs...")

    documents = []

    # Load all PDFs
    for pdf_file in pdf_files:

        print(f"\nLoading PDF: {pdf_file}")

        loader = PyPDFLoader(pdf_file)
        docs = loader.load()

        # Store PDF filename
        for doc in docs:
            doc.metadata["source"] = os.path.basename(pdf_file)

        documents.extend(docs)

    print(f"\nTotal pages loaded: {len(documents)}")

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Chunks created: {len(chunks)}")

    # Create vector store
    print("Generating embeddings...")

    db = FAISS.from_documents(
        chunks,
        embeddings
    )

    db.save_local(DB_PATH)

    print(f"\nDatabase saved to '{DB_PATH}'")

else:

    print("\nLoading existing FAISS database...")

    db = FAISS.load_local(
        DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("Database loaded successfully!")

# ==========================================
# Chat Memory
# ==========================================

chat_history = []

# ==========================================
# Chat Loop
# ==========================================

print("\n" + "=" * 60)
print("MULTI PDF RAG CHATBOT")
print("=" * 60)

while True:

    user_query = input(
        "\nAsk a question (type 'exit' to quit): "
    )

    # Exit
    if user_query.lower().strip() == "exit":
        print("\nGoodbye!")
        break

    # Show History
    if user_query.lower().strip() == "history":

        print("\nConversation History")
        print("-" * 60)

        if not chat_history:
            print("No conversation history available.")

        for q, a in chat_history:
            print(f"\nUser: {q}")
            print(f"Assistant: {a}")
            print("-" * 60)

        continue

    # Empty Input Check
    if not user_query.strip():
        print("Please enter a valid question.")
        continue

    print("\nSearching vector database...")

    # ==========================================
    # Retrieve Documents
    # ==========================================

    results = db.similarity_search_with_score(
        user_query,
        k=3
    )

    print("\n" + "=" * 60)
    print("TOP MATCHES")
    print("=" * 60)

    context_parts = []

    for i, (doc, score) in enumerate(results, start=1):

        page_num = doc.metadata.get("page", 0) + 1
        source = doc.metadata.get("source", "Unknown PDF")

        print(f"\nMatch #{i}")
        print(f"PDF File : {source}")
        print(f"Page     : {page_num}")
        print(f"Score    : {score:.4f}")
        print("-" * 50)

        print(doc.page_content[:500])

        print("-" * 50)

        context_parts.append(
            f"[Source: {source}, Page: {page_num}]\n{doc.page_content}"
        )

    # Build Context
    context = "\n\n".join(context_parts)

    # Build History
    history_text = ""

    for question, answer in chat_history:
        history_text += f"""
User: {question}
Assistant: {answer}
"""

    # Prompt
    prompt = f"""
You are a helpful assistant.

Use ONLY the provided context and conversation history.

If the answer is not found in the context, reply:

"I could not find that information in the provided PDFs."

Conversation History:
{history_text}

Context:
{context}

Current Question:
{user_query}

Answer:
"""

    # Generate Answer
    response = llm.invoke(prompt)

    answer = response.content

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)

    print(answer)

    # Save History
    chat_history.append(
        (user_query, answer)
    )

    # Keep only last 5 conversations
    if len(chat_history) > 5:
        chat_history.pop(0)

    # Show Sources
    print("\nSources Used:")

    for doc, score in results:

        source = doc.metadata.get(
            "source",
            "Unknown PDF"
        )

        page = doc.metadata.get(
            "page",
            0
        ) + 1

        print(f"{source} - Page {page}")
