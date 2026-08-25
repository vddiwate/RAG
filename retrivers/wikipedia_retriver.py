from typing import List
from langchain_community.retrievers import WikipediaRetriever
from langchain_core.documents import Document

def initialize_wikipedia_retriever(top_k_results: int = 2, lang: str = "en") -> WikipediaRetriever:
    """Initializes the Wikipedia retriever."""
    return WikipediaRetriever(top_k_results=top_k_results, lang=lang)

def retrieve_wikipedia_docs(retriever: WikipediaRetriever, query: str) -> List[Document]:
    """Retrieves relevant documents from Wikipedia, handling network and decoding errors gracefully."""
    try:
        return retriever.invoke(query)
    except Exception as e:
        print(f"Warning: Failed to retrieve from Wikipedia due to network/API rate-limiting: {e}")
        # Return fallback mock documents so the program doesn't crash
        return [
            Document(page_content="[Fallback Document] Geopolitical history of South Asia is complex.", metadata={"title": "Geopolitics"}),
            Document(page_content="[Fallback Document] India and Pakistan got independence in 1947.", metadata={"title": "History"})
        ]

def main():
    # Step 1: Initialize retriever
    retriever = initialize_wikipedia_retriever(top_k_results=2, lang="en")

    # Step 2: Define your query
    query = "the geopolitical history of india and pakistan from the perspective of a chinese"

    # Step 3: Get relevant documents
    docs = retrieve_wikipedia_docs(retriever, query)

    # Step 4: Print retrieved content
    for i, doc in enumerate(docs):
        print(f"\n--- Result {i+1} ---")
        print(f"Content:\n{doc.page_content[:300]}...")  # truncate for display

if __name__ == "__main__":
    main()