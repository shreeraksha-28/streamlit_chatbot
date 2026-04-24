from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import os

DB_PATH = "vector_db/faiss_index"
INDEX_FILE = os.path.join(DB_PATH, "index.faiss")

def create_vectorstore(documents):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Load only if index file exists
    if os.path.exists(INDEX_FILE):
        print(" Loading existing FAISS vector DB...")
        return FAISS.load_local(
            DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )

    #  Else create new DB
    print("Creating new FAISS vector DB...")
    os.makedirs(DB_PATH, exist_ok=True)

    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(DB_PATH)

    return vectorstore