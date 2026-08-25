from typing import List
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

def initialize_embeddings(model_name: str = "all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """Initializes local HuggingFace embeddings."""
    return HuggingFaceEmbeddings(model_name=model_name)

def create_vector_store(documents: List[Document], embedding_model: HuggingFaceEmbeddings) -> Chroma:
    """Creates a Chroma vector store in memory from documents."""
    return Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        collection_name="my_collection"
    )

def retrieve_documents(vectorstore: Chroma, query: str, k: int = 1) -> List[Document]:
    """Retrieves relevant documents from Chroma vector store using similarity search."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)

def main():
    # Step 1: Source documents
    documents = [
        Document(page_content="LangChain helps developers build LLM applications easily."),
        Document(page_content="Chroma is a vector database optimized for LLM-based search."),
        Document(page_content="Embeddings convert text into high-dimensional vectors."),
        Document(page_content="OpenAI provides powerful embedding models."),
    ]

    # Step 2: Initialize embedding model
    embedding_model = initialize_embeddings()

    # Step 3: Create vector store
    vectorstore = create_vector_store(documents, embedding_model)

    # Step 4: Retrieve
    query = "What is Chroma used for?"
    results = retrieve_documents(vectorstore, query, k=1)

    for i, doc in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(doc.page_content)

if __name__ == "__main__":
    main()