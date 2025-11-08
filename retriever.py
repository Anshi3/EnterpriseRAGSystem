import os
import pickle
from typing import List, Dict, Tuple
import faiss
import numpy as np
from rank_bm25 import BM25Okapi

class HybridRetriever:
    """
    Hybrid search: Semantic (FAISS) + Keyword (BM25)
    Best of both worlds for accurate retrieval
    """
    
    def __init__(self, embedding_dimension: int = 3072):
        """
        Initialize retriever
        embedding_dimension: Size of embedding vectors
        """
        self.embedding_dimension = embedding_dimension
        
        # FAISS index for semantic search
        self.index = faiss.IndexFlatL2(embedding_dimension)
        
        # Storage
        self.chunks = []  # Original text chunks
        self.embeddings = []  # Embedding vectors
        self.metadata = []  # Document metadata (filename, page, etc.)
        
        # BM25 for keyword search
        self.bm25 = None
        
        print(f"✅ Hybrid Retriever initialized (dim: {embedding_dimension})")
    
    def add_documents(self, chunks: List[str], embeddings: List[List[float]], 
                     metadata: List[Dict] = None):
        """
        Add documents to vector store
        chunks: Text chunks
        embeddings: Corresponding embeddings
        metadata: Optional metadata per chunk
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have same length!")
        
        # Store chunks
        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)
        
        # Store metadata
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{"source": "unknown"} for _ in chunks])
        
        # Add to FAISS index
        embeddings_array = np.array(embeddings).astype('float32')
        self.index.add(embeddings_array)
        
        # Build BM25 index for keyword search
        tokenized_chunks = [chunk.lower().split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)
        
        print(f"✅ Added {len(chunks)} documents. Total: {len(self.chunks)}")
    
    def semantic_search(self, query_embedding: List[float], top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Semantic search using FAISS
        Returns: List of (chunk_index, distance) tuples
        """
        if self.index.ntotal == 0:
            return []
        
        # Convert to numpy array
        query_vector = np.array([query_embedding]).astype('float32')
        
        # Search in FAISS
        distances, indices = self.index.search(query_vector, top_k)
        
        # Return results (index, distance)
        results = [(int(idx), float(dist)) for idx, dist in zip(indices[0], distances[0])]
        return results
    
    def keyword_search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Keyword search using BM25
        Returns: List of (chunk_index, score) tuples
        """
        if not self.bm25:
            return []
        
        # Tokenize query
        tokenized_query = query.lower().split()
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Return results (index, score)
        results = [(int(idx), float(scores[idx])) for idx in top_indices]
        return results
    
    def hybrid_search(self, query: str, query_embedding: List[float], 
                     top_k: int = 5, semantic_weight: float = 0.7) -> List[Dict]:
        """
        Hybrid search: Combines semantic + keyword search
        semantic_weight: Weight for semantic search (0-1)
        keyword_weight: 1 - semantic_weight
        """
        keyword_weight = 1 - semantic_weight
        
        # Get results from both methods
        semantic_results = self.semantic_search(query_embedding, top_k=top_k*2)
        keyword_results = self.keyword_search(query, top_k=top_k*2)
        
        # Normalize scores
        semantic_scores = self._normalize_scores(semantic_results, reverse=True)  # Lower distance = better
        keyword_scores = self._normalize_scores(keyword_results, reverse=False)   # Higher score = better
        
        # Combine scores
        combined_scores = {}
        
        # Add semantic scores
        for idx, score in semantic_scores.items():
            combined_scores[idx] = semantic_weight * score
        
        # Add keyword scores
        for idx, score in keyword_scores.items():
            if idx in combined_scores:
                combined_scores[idx] += keyword_weight * score
            else:
                combined_scores[idx] = keyword_weight * score
        
        # Sort by combined score
        sorted_indices = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        # Prepare results
        results = []
        for idx, score in sorted_indices:
            results.append({
                "text": self.chunks[idx],
                "score": float(score),
                "metadata": self.metadata[idx],
                "index": idx
            })
        
        return results
    
    def _normalize_scores(self, results: List[Tuple[int, float]], reverse: bool = False) -> Dict[int, float]:
        """
        Normalize scores to 0-1 range
        reverse: If True, lower values are better (for distances)
        """
        if not results:
            return {}
        
        scores = [score for _, score in results]
        min_score = min(scores)
        max_score = max(scores)
        
        # Avoid division by zero
        if max_score == min_score:
            return {idx: 1.0 for idx, _ in results}
        
        normalized = {}
        for idx, score in results:
            norm_score = (score - min_score) / (max_score - min_score)
            
            # Reverse if needed (for distances)
            if reverse:
                norm_score = 1 - norm_score
            
            normalized[idx] = norm_score
        
        return normalized
    
    def save(self, filepath: str):
        """Save vector store to disk"""
        # Save FAISS index
        faiss.write_index(self.index, f"{filepath}.faiss")
        
        # Save other data
        data = {
            "chunks": self.chunks,
            "embeddings": self.embeddings,
            "metadata": self.metadata,
            "embedding_dimension": self.embedding_dimension
        }
        
        with open(f"{filepath}.pkl", "wb") as f:
            pickle.dump(data, f)
        
        print(f"✅ Saved vector store to {filepath}")
    
    def load(self, filepath: str):
        """Load vector store from disk"""
        # Load FAISS index
        self.index = faiss.read_index(f"{filepath}.faiss")
        
        # Load other data
        with open(f"{filepath}.pkl", "rb") as f:
            data = pickle.load(f)
        
        self.chunks = data["chunks"]
        self.embeddings = data["embeddings"]
        self.metadata = data["metadata"]
        self.embedding_dimension = data["embedding_dimension"]
        
        # Rebuild BM25
        tokenized_chunks = [chunk.lower().split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)
        
        print(f"✅ Loaded vector store from {filepath}")
        print(f"   Total documents: {len(self.chunks)}")


# Test
if __name__ == "__main__":
    print("🚀 Testing Hybrid Retriever...")
    
    # Sample data
    chunks = [
        "Machine learning is a subset of artificial intelligence",
        "Deep learning uses neural networks with multiple layers",
        "Python is a popular programming language for AI",
        "Natural language processing deals with text and speech"
    ]
    
    # Dummy embeddings (normally from EmbeddingGenerator)
    embeddings = [np.random.rand(3072).tolist() for _ in chunks]
    
    # Initialize retriever
    retriever = HybridRetriever(embedding_dimension=3072)
    
    # Add documents
    retriever.add_documents(chunks, embeddings)
    
    # Test search
    query = "What is machine learning?"
    query_embedding = np.random.rand(3072).tolist()
    
    results = retriever.hybrid_search(query, query_embedding, top_k=2)
    
    print(f"\n🔍 Query: {query}")
    print(f"📊 Results:")
    for i, result in enumerate(results, 1):
        print(f"{i}. Score: {result['score']:.4f}")
        print(f"   Text: {result['text'][:100]}...")