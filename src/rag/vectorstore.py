from langchain_community.vectorstores import Chroma
from langchain.embeddings import SentenceTransformerEmbeddings

def build_vectorstore(chunks, persist_dir: str = "db"):
    """
    Build (or update) a Chroma vectorstore from LangChain Document chunks.
    Returns the vectordb instance.
    """
    embedding = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=persist_dir
    )
    # persist to disk
    vectordb.persist()
    return vectordb
