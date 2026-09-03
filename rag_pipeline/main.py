"""End-to-end RAG pipeline orchestrator and interactive CLI application."""
import os
import sys
from typing import List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rag_pipeline.config import CONFIG, RAGConfig
from rag_pipeline.loader import DocumentLoader
from rag_pipeline.splitter import DocumentSplitter
from rag_pipeline.vectorstore import VectorStoreManager
from rag_pipeline.retriever import RAGRetriever
from rag_pipeline.generator import RAGGenerator
from rag_pipeline.logger import get_logger

logger = get_logger("main")


class RAGPipeline:
    def __init__(self, config: Optional[RAGConfig] = None):
        """Initializes the RAG pipeline with loader, splitter, and vector manager."""
        self.config = config or CONFIG
        self.loader = DocumentLoader(supported_extensions=self.config.SUPPORTED_EXTENSIONS)
        self.splitter = DocumentSplitter(
            chunk_size=self.config.DEFAULT_CHUNK_SIZE,
            chunk_overlap=self.config.DEFAULT_CHUNK_OVERLAP,
            separators=self.config.SPLITTER_SEPARATORS
        )
        self.vector_manager = VectorStoreManager(
            model_name=self.config.EMBEDDING_MODEL_NAME,
            default_save_path=self.config.VECTOR_STORE_PATH
        )
        self.vectorstore = None
        self.retriever = None
        self.generator = None

        logger.info("RAGPipeline initialized successfully.")

    def ingest(self, file_paths: List[str], force_reindex: bool = False) -> None:
        """Loads documents, splits into chunks, and builds/persists vector store."""
        if not force_reindex and os.path.exists(self.config.VECTOR_STORE_PATH):
            logger.info("Found existing vector store index. Loading from disk...")
            self.vectorstore = self.vector_manager.load_vectorstore()
            if self.vectorstore is not None:
                self._setup_retrieval_and_generation()
                return

        logger.info(f"Starting ingestion for {len(file_paths)} file(s)...")
        try:
            raw_docs = self.loader.load_multiple_documents(file_paths)
            if not raw_docs:
                raise ValueError("No documents loaded from the provided file paths.")

            chunks = self.splitter.split_documents(raw_docs)
            self.vectorstore = self.vector_manager.build_vectorstore(
                chunks=chunks,
                save_path=self.config.VECTOR_STORE_PATH
            )
            self._setup_retrieval_and_generation()
            logger.info("Ingestion and vector indexing completed successfully.")

        except Exception as e:
            logger.exception(f"Error during document ingestion: {e}")
            raise RuntimeError(f"Ingestion pipeline failed: {e}") from e

    def _setup_retrieval_and_generation(self) -> None:
        """Configures retriever and generator once vector store is initialized."""
        if self.vectorstore is None:
            raise ValueError("Vector store is not initialized.")

        rag_retriever = RAGRetriever(self.vectorstore)
        self.retriever = rag_retriever.get_retriever(
            search_type=self.config.DEFAULT_SEARCH_TYPE,
            k=self.config.DEFAULT_TOP_K
        )
        self.generator = RAGGenerator(
            retriever=self.retriever,
            model_name=self.config.GROQ_MODEL_NAME,
            temperature=self.config.LLM_TEMPERATURE
        )
        logger.info("Retriever and Generator components configured successfully.")

    def query(self, question: str) -> str:
        """Processes a question through the RAG pipeline and returns the synthesized answer."""
        if not self.generator:
            error_msg = "Pipeline is not initialized. Run ingest() first."
            logger.error(error_msg)
            return error_msg

        try:
            return self.generator.generate_answer(question)
        except Exception as e:
            logger.exception(f"Error querying RAG pipeline: {e}")
            return f"An error occurred while answering your question: {e}"

    def start_interactive_session(self, file_paths: List[str] = None, force_reindex: bool = False) -> None:
        """Starts an interactive CLI session for continuous question answering."""
        default_files = file_paths or [
            os.path.join(self.config.PROJECT_ROOT, "cricket.txt"),
            os.path.join(self.config.PROJECT_ROOT, "Agile.pdf")
        ]

        self.ingest(file_paths=default_files, force_reindex=force_reindex)
        logger.info("RAG Interactive Session started.")

        while True:
            try:
                user_query = input("Enter Question (or 'exit' to quit): ").strip()
                if not user_query:
                    continue

                if user_query.lower() in ["exit", "quit", "q"]:
                    logger.info("Exiting RAG interactive session.")
                    break

                answer = self.query(user_query)
                logger.info(f"Response: {answer}")

            except KeyboardInterrupt:
                logger.info("Session interrupted by user.")
                break
            except Exception as e:
                logger.error(f"Execution error: {e}")


if __name__ == "__main__":
    pipeline = RAGPipeline()
    pipeline.start_interactive_session(force_reindex=False)
