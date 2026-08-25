from typing import List
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

def initialize_embeddings(model_name: str = "all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """Initializes local HuggingFace embeddings."""
    return HuggingFaceEmbeddings(model_name=model_name)

def create_faiss_store(documents: List[Document], embedding_model: HuggingFaceEmbeddings, save_path: str = "my_faiss_index") -> FAISS:
    """Creates a FAISS vector store and saves it locally."""
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embedding_model
    )
    vectorstore.save_local(save_path)
    return vectorstore

def retrieve_mmr_documents(vectorstore: FAISS, query: str, k: int = 3, lambda_mult: float = 0.5) -> List[Document]:
    """Retrieves diverse documents from FAISS using MMR (Maximal Marginal Relevance)."""
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "lambda_mult": lambda_mult}
    )
    return retriever.invoke(query)

def main():
    # Step 1: Sample documents
    docs = [
        Document(page_content="LangChain makes it easy to work with LLMs."),
        Document(page_content="LangChain is used to build LLM based applications."),
        Document(page_content="Chroma is used to store and search document embeddings."),
        Document(page_content="Embeddings are vector representations of text."),
        Document(page_content="MMR helps you get diverse results when doing similarity search."),
        Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
    ]

    # Step 2: Initialize embedding model
    embedding_model = initialize_embeddings()

    # Step 3: Create and save FAISS vector store
    vectorstore = create_faiss_store(docs, embedding_model)

    # Step 4: Retrieve with MMR
    query = "What is langchain?"
    results = retrieve_mmr_documents(vectorstore, query, k=3, lambda_mult=0.5)

    for i, doc in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(doc.page_content)

if __name__ == "__main__":
    main()