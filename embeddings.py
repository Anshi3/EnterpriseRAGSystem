import os
from typing import List
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
import numpy as np

# Load environment variables
load_dotenv()

class EmbeddingGenerator:
    """OpenAI embeddings generate karta hai using LangChain"""
    
    def __init__(self):
        """OpenAI embeddings initialize"""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in .env file")
        
        self.model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
        
        # LangChain OpenAI Embeddings (more stable)
        self.embeddings = OpenAIEmbeddings(
            model=self.model,
            openai_api_key=api_key
        )
        
        print(f"Embedding Generator initialized with model: {self.model}")
    
    def generate_embedding(self, text: str) -> List[float]:
        """Single text ke liye embedding"""
        try:
            embedding = self.embeddings.embed_query(text)
            return embedding
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return []
    
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Batch embeddings"""
        try:
            print(f"Generating embeddings for {len(texts)} texts...")
            embeddings = self.embeddings.embed_documents(texts)
            print(f"Successfully generated {len(embeddings)} embeddings")
            return embeddings
        except Exception as e:
            print(f"Error in batch embeddings: {e}")
            return [[] for _ in texts]
    
    def get_embedding_dimension(self) -> int:
        """Embedding dimension"""
        if "large" in self.model:
            return 3072
        else:
            return 1536
    
    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Cosine similarity"""
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
        except Exception as e:
            print(f"Error computing similarity: {e}")
            return 0.0


# Test
if __name__ == "__main__":
    generator = EmbeddingGenerator()
    
    test_text = "What is artificial intelligence?"
    embedding = generator.generate_embedding(test_text)
    print(f"Embedding dimension: {len(embedding)}")
    print(f"First 5 values: {embedding[:5]}")
    
    test_texts = [
        "Machine learning is AI",
        "Deep learning uses neural networks"
    ]
    batch_embeddings = generator.generate_embeddings_batch(test_texts)
    print(f"Generated {len(batch_embeddings)} embeddings")