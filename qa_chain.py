import os
from typing import List, Dict
from dotenv import load_dotenv
import requests

# Load environment
load_dotenv()

class QAChain:
    """
    Question Answering chain using RAG
    Retrieves relevant chunks → Generates answer using GPT
    """
    
    def __init__(self, retriever, embedding_generator):
        """
        Initialize QA chain
        retriever: HybridRetriever instance
        embedding_generator: EmbeddingGenerator instance
        """
        self.retriever = retriever
        self.embedding_generator = embedding_generator
        
        # OpenAI config
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("MODEL_NAME", "gpt-4.1-mini")
        self.url = "https://api.openai.com/v1/chat/completions"
        
        # RAG config
        self.top_k = 5  # Number of chunks to retrieve
        self.semantic_weight = 0.7  # Weight for semantic search
        
        print(f"✅ QA Chain initialized with model: {self.model}")
    
    def create_prompt(self, question: str, context_chunks: List[Dict]) -> str:
        """
        Create prompt for GPT with context
        """
        # Build context from retrieved chunks
        context = "\n\n".join([
            f"[Document {i+1}]:\n{chunk['text']}"
            for i, chunk in enumerate(context_chunks)
        ])
        
        # System prompt
        system_prompt = """You are an intelligent document assistant. Your job is to answer questions based ONLY on the provided context.

Rules:
1. Answer ONLY using information from the context provided
2. If the answer is not in the context, say "I don't have enough information to answer this question"
3. Be concise and accurate
4. If multiple documents mention the answer, synthesize the information
5. Cite which document number you're using if helpful
"""
        
        # User prompt with context
        user_prompt = f"""Context from documents:
{context}

Question: {question}

Answer:"""
        
        return system_prompt, user_prompt
    
    def generate_answer(self, question: str, context_chunks: List[Dict]) -> Dict:
        """
        Generate answer using GPT
        Returns dict with answer, sources, etc.
        """
        # Create prompt
        system_prompt, user_prompt = self.create_prompt(question, context_chunks)
        
        # Prepare API request
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.3,  # Lower = more focused answers
            "max_tokens": 500
        }
        
        try:
            # Call OpenAI API
            response = requests.post(self.url, headers=headers, json=data)
            response.raise_for_status()
            
            result = response.json()
            answer = result["choices"][0]["message"]["content"]
            
            return {
                "answer": answer,
                "sources": context_chunks,
                "success": True
            }
            
        except Exception as e:
            print(f"❌ Error generating answer: {e}")
            return {
                "answer": "Sorry, I encountered an error generating the answer.",
                "sources": [],
                "success": False,
                "error": str(e)
            }
    
    def answer_question(self, question: str, top_k: int = None) -> Dict:
        """
        Complete RAG pipeline: Question → Retrieve → Generate
        
        Returns:
        {
            "question": str,
            "answer": str,
            "sources": List[Dict],
            "success": bool
        }
        """
        if top_k is None:
            top_k = self.top_k
        
        print(f"\n🔍 Question: {question}")
        
        # Step 1: Generate query embedding
        print("📊 Generating query embedding...")
        query_embedding = self.embedding_generator.generate_embedding(question)
        
        if not query_embedding:
            return {
                "question": question,
                "answer": "Error: Could not generate query embedding",
                "sources": [],
                "success": False
            }
        
        # Step 2: Retrieve relevant chunks
        print(f"🔎 Retrieving top {top_k} relevant chunks...")
        context_chunks = self.retriever.hybrid_search(
            query=question,
            query_embedding=query_embedding,
            top_k=top_k,
            semantic_weight=self.semantic_weight
        )
        
        if not context_chunks:
            return {
                "question": question,
                "answer": "No relevant information found in the documents.",
                "sources": [],
                "success": False
            }
        
        print(f"✅ Retrieved {len(context_chunks)} chunks")
        
        # Step 3: Generate answer
        print("🤖 Generating answer with GPT...")
        result = self.generate_answer(question, context_chunks)
        
        # Add question to result
        result["question"] = question
        
        if result["success"]:
            print(f"✅ Answer generated!")
        
        return result
    
    def batch_answer(self, questions: List[str]) -> List[Dict]:
        """
        Answer multiple questions
        """
        results = []
        
        print(f"\n📝 Answering {len(questions)} questions...")
        
        for i, question in enumerate(questions, 1):
            print(f"\n--- Question {i}/{len(questions)} ---")
            result = self.answer_question(question)
            results.append(result)
        
        return results
    
    def format_result(self, result: Dict) -> str:
        """
        Format result for display
        """
        output = f"""
{'='*60}
QUESTION: {result['question']}
{'='*60}

ANSWER:
{result['answer']}

SOURCES ({len(result['sources'])} documents):
"""
        
        for i, source in enumerate(result['sources'], 1):
            output += f"\n{i}. Score: {source['score']:.4f}"
            output += f"\n   Metadata: {source['metadata']}"
            output += f"\n   Text: {source['text'][:200]}..."
            output += "\n"
        
        output += f"\n{'='*60}\n"
        
        return output


# Test
if __name__ == "__main__":
    print("🚀 Testing QA Chain...")
    print("⚠️  Note: This requires retriever with documents loaded")
    print("Run this test after setting up the full pipeline in main.py")
    
    # Placeholder test
    print("✅ QA Chain module loaded successfully!")
# ```

# ---

# ## **Code Explanation (Interview ke liye):**

# ### **1. RAG Pipeline Flow:**
# ```
# Question → Query Embedding → Hybrid Search → 
# Top K Chunks → Prompt Engineering → GPT → Answer
# ```

# ### **2. Prompt Engineering:**

# **System Prompt:**
# - Sets behavior: "Answer ONLY from context"
# - Prevents hallucination
# - Ensures grounded responses

# **User Prompt:**
# ```
# Context: [Retrieved chunks]
# Question: [User question]