from langchain.text_splitter import RecursiveCharacterTextSplitter

def split_into_chunks(docs, chunk_size: int = 1000, overlap: int = 150):
    """
    Split LangChain Document objects into chunks suitable for embeddings.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )
    return splitter.split_documents(docs)
