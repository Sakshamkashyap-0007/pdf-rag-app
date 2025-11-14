def retrieve_relevant_chunks(vectordb, query: str, k: int = 3):
    """
    Run similarity search and return a combined context string and raw results (doc, score).
    """
    results = vectordb.similarity_search_with_score(query, k=k)

    # Format context: score + page content
    formatted_context = "\n\n".join(
        [f"Score: {score}\n{doc.page_content}" for doc, score in results]
    )
    return formatted_context, results
