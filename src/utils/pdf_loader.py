from langchain.document_loaders import PyPDFLoader
from typing import List

def load_pdfs(paths: List[str]):
    """
    Load PDFs and return LangChain Document objects.
    """
    docs = []
    for path in paths:
        loader = PyPDFLoader(path)
        docs.extend(loader.load())
    return docs
