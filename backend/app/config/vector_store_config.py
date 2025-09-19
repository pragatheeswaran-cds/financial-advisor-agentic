"""
Vector store configuration for ChromaDB and embeddings
"""
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional
import logging
import os

from .settings import settings

logger = logging.getLogger(__name__)


class VectorStoreConfig:
    """Configuration and management for vector database operations"""
    
    def __init__(self):
        self.persist_directory = settings.chroma_persist_directory
        self.embedding_model_name = settings.embedding_model
        self.embedding_model = None
        self.chroma_client = None
        self.collections = {}
        
        # Ensure persist directory exists
        os.makedirs(self.persist_directory, exist_ok=True)
        
        self._initialize_embedding_model()
        self._initialize_chroma_client()
    
    def _initialize_embedding_model(self):
        """Initialize the sentence transformer model for embeddings"""
        try:
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            logger.info(f"Embedding model '{self.embedding_model_name}' loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def _initialize_chroma_client(self):
        """Initialize ChromaDB client with persistence"""
        try:
            self.chroma_client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            logger.info(f"ChromaDB client initialized with persistence at {self.persist_directory}")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB client: {e}")
            raise
    
    def get_or_create_collection(self, collection_name: str, metadata: Optional[Dict] = None) -> chromadb.Collection:
        """Get or create a ChromaDB collection"""
        try:
            if collection_name not in self.collections:
                self.collections[collection_name] = self.chroma_client.get_or_create_collection(
                    name=collection_name,
                    metadata=metadata or {}
                )
                logger.info(f"Collection '{collection_name}' ready")
            
            return self.collections[collection_name]
        except Exception as e:
            logger.error(f"Failed to get/create collection '{collection_name}': {e}")
            raise
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings for a list of texts"""
        try:
            embeddings = self.embedding_model.encode(texts, convert_to_tensor=False)
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Failed to create embeddings: {e}")
            raise
    
    def add_documents(
        self,
        collection_name: str,
        documents: List[str],
        metadatas: List[Dict[str, Any]],
        ids: List[str]
    ):
        """Add documents to a collection"""
        try:
            collection = self.get_or_create_collection(collection_name)
            embeddings = self.create_embeddings(documents)
            
            collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            logger.info(f"Added {len(documents)} documents to collection '{collection_name}'")
        except Exception as e:
            logger.error(f"Failed to add documents to collection '{collection_name}': {e}")
            raise
    
    def query_documents(
        self,
        collection_name: str,
        query_text: str,
        n_results: int = 5,
        where: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Query documents from a collection"""
        try:
            collection = self.get_or_create_collection(collection_name)
            query_embedding = self.create_embeddings([query_text])
            
            results = collection.query(
                query_embeddings=query_embedding,
                n_results=n_results,
                where=where
            )
            
            return results
        except Exception as e:
            logger.error(f"Failed to query collection '{collection_name}': {e}")
            raise
    
    def delete_collection(self, collection_name: str):
        """Delete a collection"""
        try:
            self.chroma_client.delete_collection(name=collection_name)
            if collection_name in self.collections:
                del self.collections[collection_name]
            logger.info(f"Collection '{collection_name}' deleted")
        except Exception as e:
            logger.error(f"Failed to delete collection '{collection_name}': {e}")
            raise
    
    def list_collections(self) -> List[str]:
        """List all collections"""
        try:
            collections = self.chroma_client.list_collections()
            return [col.name for col in collections]
        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            raise
    
    def get_collection_stats(self, collection_name: str) -> Dict[str, Any]:
        """Get statistics for a collection"""
        try:
            collection = self.get_or_create_collection(collection_name)
            count = collection.count()
            return {
                "name": collection_name,
                "document_count": count,
                "embedding_model": self.embedding_model_name
            }
        except Exception as e:
            logger.error(f"Failed to get stats for collection '{collection_name}': {e}")
            raise


# Global vector store instance
vector_store = VectorStoreConfig()
