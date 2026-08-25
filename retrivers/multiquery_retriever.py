from typing import List
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_groq import ChatGroq
from dotenv import load_dotenv

# Load environment variables (API keys)
load_dotenv()

def initialize_embeddings(model_name: str = "all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """Initializes local HuggingFace embeddings."""
    return HuggingFaceEmbeddings(model_name=model_name)

def create_faiss_store(documents: List[Document], embedding_model: HuggingFaceEmbeddings) -> FAISS:
    """Creates a FAISS vector store in memory from documents."""
    return FAISS.from_documents(documents=documents, embedding=embedding_model)

def initialize_groq_llm(model: str = "groq/compound", temperature: float = 0.0) -> ChatGroq:
    """Initializes ChatGroq LLM."""
    return ChatGroq(model=model, temperature=temperature)

def run_similarity_retrieval(vectorstore: FAISS, query: str, k: int = 5) -> List[Document]:
    """Runs a standard similarity search retrieval."""
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})
    return retriever.invoke(query)

def run_multiquery_retrieval(vectorstore: FAISS, llm: ChatGroq, query: str, k: int = 5) -> List[Document]:
    """Runs a MultiQuery search retrieval."""
    multiquery_retriever = MultiQueryRetriever.from_llm(
        retriever=vectorstore.as_retriever(search_kwargs={"k": k}),
        llm=llm
    )
    return multiquery_retriever.invoke(query)

def main():
    # Step 1: Health & wellness source documents
    all_docs = [
        Document(page_content="Regular walking boosts heart health and can reduce symptoms of depression.", metadata={"source": "H1"}),
        Document(page_content="Consuming leafy greens and fruits helps detox the body and improve longevity.", metadata={"source": "H2"}),
        Document(page_content="Deep sleep is crucial for cellular repair and emotional regulation.", metadata={"source": "H3"}),
        Document(page_content="Mindfulness and controlled breathing lower cortisol and improve mental clarity.", metadata={"source": "H4"}),
        Document(page_content="Drinking sufficient water throughout the day helps maintain metabolism and energy.", metadata={"source": "H5"}),
        Document(page_content="The solar energy system in modern homes helps balance electricity demand.", metadata={"source": "I1"}),
        Document(page_content="Python balances readability with power, making it a popular system design language.", metadata={"source": "I2"}),
        Document(page_content="Photosynthesis enables plants to produce energy by converting sunlight.", metadata={"source": "I3"}),
        Document(page_content="The 2022 FIFA World Cup was held in Qatar and drew global energy and excitement.", metadata={"source": "I4"}),
        Document(page_content="Black holes bend spacetime and store immense gravitational energy.", metadata={"source": "I5"}),
    ]

    # Step 2: Initialize embedding model
    embedding_model = initialize_embeddings()

    # Step 3: Create vector store
    vectorstore = create_faiss_store(all_docs, embedding_model)

    # Step 4: Initialize Groq LLM
    llm = initialize_groq_llm()

    # Step 5: Retrieve using both methods
    query = "How to improve energy levels and maintain balance?"
    
    print(f"Query: {query}")
    print("\n--- Running Similarity Retrieval ---")
    similarity_results = run_similarity_retrieval(vectorstore, query, k=5)
    for i, doc in enumerate(similarity_results):
        print(f"Result {i+1}: {doc.page_content}")

    print("\n" + "*"*50 + " Running MultiQuery Retrieval " + "*"*50)
    multiquery_results = run_multiquery_retrieval(vectorstore, llm, query, k=5)
    for i, doc in enumerate(multiquery_results):
        print(f"Result {i+1}: {doc.page_content}")

if __name__ == "__main__":
    main()
