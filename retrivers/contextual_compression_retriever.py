from typing import List
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_groq import ChatGroq
from dotenv import load_dotenv

# Load API keys from .env
load_dotenv()

def initialize_embeddings(model_name: str = "all-MiniLM-L6-v2") -> HuggingFaceEmbeddings:
    """Initializes local HuggingFace embeddings."""
    return HuggingFaceEmbeddings(model_name=model_name)

def create_faiss_store(documents: List[Document], embedding_model: HuggingFaceEmbeddings) -> FAISS:
    """Creates a FAISS vector store in memory from documents."""
    return FAISS.from_documents(documents=documents, embedding=embedding_model)

def initialize_groq_llm(model: str = "groq/compound-mini", temperature: float = 0.0) -> ChatGroq:
    """Initializes ChatGroq LLM for compression."""
    return ChatGroq(model=model, temperature=temperature)

def create_compression_retriever(base_retriever, llm: ChatGroq) -> ContextualCompressionRetriever:
    """Creates and returns a contextual compression retriever."""
    # Set up the LLM-based document compressor
    compressor = LLMChainExtractor.from_llm(llm)
    
    # Create the contextual compression retriever wrapping the base retriever
    return ContextualCompressionRetriever(
        base_retriever=base_retriever,
        base_compressor=compressor
    )

def main():
    # Step 1: Sample health, science, and history documents
    docs = [
        Document(page_content=(
            """The Grand Canyon is one of the most visited natural wonders in the world.
            Photosynthesis is the process by which green plants convert sunlight into energy.
            Millions of tourists travel to see it every year. The rocks date back millions of years."""
        ), metadata={"source": "Doc1"}),

        Document(page_content=(
            """In medieval Europe, castles were built primarily for defense.
            The chlorophyll in plant cells captures sunlight during photosynthesis.
            Knights wore armor made of metal. Siege weapons were often used to breach castle walls."""
        ), metadata={"source": "Doc2"}),

        Document(page_content=(
            """Basketball was invented by Dr. James Naismith in the late 19th century.
            It was originally played with a soccer ball and peach baskets. NBA is now a global league."""
        ), metadata={"source": "Doc3"}),

        Document(page_content=(
            """The history of cinema began in the late 1800s. Silent films were the earliest form.
            Thomas Edison was among the pioneers. Photosynthesis does not occur in animal cells.
            Modern filmmaking involves complex CGI and sound design."""
        ), metadata={"source": "Doc4"})
    ]

    # Step 2: Initialize embeddings
    embedding_model = initialize_embeddings()

    # Step 3: Create vector store and retriever
    vectorstore = create_faiss_store(docs, embedding_model)
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    # Step 4: Initialize Groq LLM and create compression retriever
    llm = initialize_groq_llm()
    compression_retriever = create_compression_retriever(base_retriever, llm)

    # Step 5: Query the retriever
    query = "What is photosynthesis?"
    print(f"Query: {query}")
    print("\n--- Running Contextual Compression Retrieval ---")
    compressed_results = compression_retriever.invoke(query)

    for i, doc in enumerate(compressed_results):
        print(f"\nResult {i+1}:")
        print(doc.page_content)

if __name__ == "__main__":
    main()
