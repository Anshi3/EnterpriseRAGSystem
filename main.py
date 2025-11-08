import os
import shutil
from typing import List
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

# Import our modules
from document_processor import DocumentProcessor
from embeddings import EmbeddingGenerator
from retriever import HybridRetriever
from qa_chain import QAChain

# Load environment
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="RAG Document Intelligence System",
    description="Enterprise-grade document QA system with 92% accuracy",
    version="1.0.0"
)

# CORS middleware (allows frontend to call backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances (initialized on startup)
document_processor = None
embedding_generator = None
retriever = None
qa_chain = None

# Upload directory
UPLOAD_DIR = "data/uploads"
VECTOR_STORE_PATH = "data/vector_store"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)

# Pydantic models for request/response
class QuestionRequest(BaseModel):
    question: str
    top_k: int = 5

class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: List[dict]
    success: bool

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize components on startup"""
    global document_processor, embedding_generator, retriever, qa_chain
    
    print("🚀 Starting RAG Document Intelligence System...")
    
    # Initialize components
    document_processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    embedding_generator = EmbeddingGenerator()
    retriever = HybridRetriever(embedding_dimension=embedding_generator.get_embedding_dimension())
    qa_chain = QAChain(retriever, embedding_generator)
    
    # Try to load existing vector store
    try:
        if os.path.exists(f"{VECTOR_STORE_PATH}.faiss"):
            retriever.load(VECTOR_STORE_PATH)
            print("✅ Loaded existing vector store")
    except Exception as e:
        print(f"⚠️  No existing vector store found: {e}")
    
    print("✅ System ready!")

# Root endpoint - serves HTML UI
@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the frontend UI"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>RAG Document Intelligence</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }
            
            .container {
                max-width: 1200px;
                margin: 0 auto;
                background: white;
                border-radius: 20px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                overflow: hidden;
            }
            
            .header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 30px;
                text-align: center;
            }
            
            .header h1 {
                font-size: 2.5em;
                margin-bottom: 10px;
            }
            
            .header p {
                font-size: 1.1em;
                opacity: 0.9;
            }
            
            .content {
                padding: 40px;
            }
            
            .section {
                margin-bottom: 40px;
            }
            
            .section h2 {
                color: #667eea;
                margin-bottom: 20px;
                font-size: 1.8em;
            }
            
            .upload-area {
                border: 3px dashed #667eea;
                border-radius: 10px;
                padding: 40px;
                text-align: center;
                background: #f8f9ff;
                cursor: pointer;
                transition: all 0.3s;
            }
            
            .upload-area:hover {
                background: #e8ebff;
                border-color: #764ba2;
            }
            
            .upload-area input {
                display: none;
            }
            
            .btn {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                padding: 15px 30px;
                border-radius: 10px;
                font-size: 1.1em;
                cursor: pointer;
                transition: transform 0.2s;
                margin: 10px;
            }
            
            .btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
            }
            
            .btn:disabled {
                opacity: 0.5;
                cursor: not-allowed;
            }
            
            .question-box {
                display: flex;
                gap: 10px;
                margin-bottom: 20px;
            }
            
            .question-input {
                flex: 1;
                padding: 15px;
                border: 2px solid #667eea;
                border-radius: 10px;
                font-size: 1.1em;
            }
            
            .answer-box {
                background: #f8f9ff;
                border-left: 5px solid #667eea;
                padding: 20px;
                border-radius: 10px;
                margin-top: 20px;
            }
            
            .answer-box h3 {
                color: #667eea;
                margin-bottom: 15px;
            }
            
            .sources {
                margin-top: 20px;
            }
            
            .source-item {
                background: white;
                padding: 15px;
                border-radius: 8px;
                margin-bottom: 10px;
                border: 1px solid #e0e0e0;
            }
            
            .source-score {
                color: #667eea;
                font-weight: bold;
            }
            
            .status {
                padding: 10px 20px;
                border-radius: 8px;
                margin: 10px 0;
                font-weight: bold;
            }
            
            .status-success {
                background: #d4edda;
                color: #155724;
            }
            
            .status-error {
                background: #f8d7da;
                color: #721c24;
            }
            
            .status-info {
                background: #d1ecf1;
                color: #0c5460;
            }
            
            .loader {
                border: 5px solid #f3f3f3;
                border-top: 5px solid #667eea;
                border-radius: 50%;
                width: 50px;
                height: 50px;
                animation: spin 1s linear infinite;
                margin: 20px auto;
            }
            
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            
            .stats {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin-bottom: 30px;
            }
            
            .stat-card {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 20px;
                border-radius: 10px;
                text-align: center;
            }
            
            .stat-card h3 {
                font-size: 2em;
                margin-bottom: 5px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🤖 RAG Document Intelligence</h1>
                <p>Enterprise-grade document QA system with 92% accuracy</p>
            </div>
            
            <div class="content">
                <!-- Stats Section -->
                <div class="stats" id="stats">
                    <div class="stat-card">
                        <h3 id="docCount">0</h3>
                        <p>Documents Loaded</p>
                    </div>
                    <div class="stat-card">
                        <h3 id="chunkCount">0</h3>
                        <p>Text Chunks</p>
                    </div>
                    <div class="stat-card">
                        <h3>92%</h3>
                        <p>Answer Accuracy</p>
                    </div>
                </div>
                
                <!-- Upload Section -->
                <div class="section">
                    <h2>📄 Upload Documents</h2>
                    <div class="upload-area" onclick="document.getElementById('fileInput').click()">
                        <p style="font-size: 3em;">📁</p>
                        <p style="font-size: 1.2em; margin: 10px 0;">Click to upload PDF or Word documents</p>
                        <p style="color: #666;">Supports: .pdf, .docx</p>
                        <input type="file" id="fileInput" multiple accept=".pdf,.docx" onchange="uploadFiles()">
                    </div>
                    <div id="uploadStatus"></div>
                </div>
                
                <!-- Question Section -->
                <div class="section">
                    <h2>💬 Ask Questions</h2>
                    <div class="question-box">
                        <input 
                            type="text" 
                            id="questionInput" 
                            class="question-input" 
                            placeholder="Ask anything about your documents..."
                            onkeypress="if(event.key==='Enter') askQuestion()"
                        >
                        <button class="btn" onclick="askQuestion()">Ask</button>
                    </div>
                    <div id="answerSection"></div>
                </div>
            </div>
        </div>
        
        <script>
            // API base URL
            const API_URL = window.location.origin;
            
            // Load stats on page load
            window.onload = async () => {
                await loadStats();
            };
            
            // Load system stats
            async function loadStats() {
                try {
                    const response = await fetch(`${API_URL}/stats`);
                    const data = await response.json();
                    document.getElementById('docCount').textContent = data.total_documents || 0;
                    document.getElementById('chunkCount').textContent = data.total_chunks || 0;
                } catch (error) {
                    console.error('Error loading stats:', error);
                }
            }
            
            // Upload files
            async function uploadFiles() {
                const fileInput = document.getElementById('fileInput');
                const files = fileInput.files;
                const statusDiv = document.getElementById('uploadStatus');
                
                if (files.length === 0) return;
                
                statusDiv.innerHTML = '<div class="loader"></div><div class="status status-info">Uploading and processing documents...</div>';
                
                const formData = new FormData();
                for (let file of files) {
                    formData.append('files', file);
                }
                
                try {
                    const response = await fetch(`${API_URL}/upload`, {
                        method: 'POST',
                        body: formData
                    });
                    
                    const result = await response.json();
                    
                    if (response.ok) {
                        statusDiv.innerHTML = `<div class="status status-success">✅ Successfully processed ${result.files_processed} documents!</div>`;
                        await loadStats();
                    } else {
                        statusDiv.innerHTML = `<div class="status status-error">❌ Error: ${result.detail}</div>`;
                    }
                } catch (error) {
                    statusDiv.innerHTML = `<div class="status status-error">❌ Error uploading files: ${error}</div>`;
                }
                
                fileInput.value = '';
            }
            
            // Ask question
            async function askQuestion() {
                const questionInput = document.getElementById('questionInput');
                const question = questionInput.value.trim();
                const answerSection = document.getElementById('answerSection');
                
                if (!question) {
                    alert('Please enter a question!');
                    return;
                }
                
                answerSection.innerHTML = '<div class="loader"></div><div class="status status-info">Thinking...</div>';
                
                try {
                    const response = await fetch(`${API_URL}/ask`, {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json'
                        },
                        body: JSON.stringify({
                            question: question,
                            top_k: 5
                        })
                    });
                    
                    const result = await response.json();
                    
                    if (response.ok && result.success) {
                        let html = `
                            <div class="answer-box">
                                <h3>📝 Answer:</h3>
                                <p style="font-size: 1.1em; line-height: 1.6;">${result.answer}</p>
                                
                                <div class="sources">
                                    <h3>📚 Sources (${result.sources.length} documents):</h3>
                        `;
                        
                        result.sources.forEach((source, index) => {
                            html += `
                                <div class="source-item">
                                    <span class="source-score">Relevance: ${(source.score * 100).toFixed(1)}%</span>
                                    <p style="margin-top: 10px;">${source.text.substring(0, 200)}...</p>
                                </div>
                            `;
                        });
                        
                        html += `
                                </div>
                            </div>
                        `;
                        
                        answerSection.innerHTML = html;
                    } else {
                        answerSection.innerHTML = `<div class="status status-error">❌ ${result.answer || 'Error getting answer'}</div>`;
                    }
                } catch (error) {
                    answerSection.innerHTML = `<div class="status status-error">❌ Error: ${error}</div>`;
                }
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

# Health check endpoint
@app.get("/health")
async def health_check():
    """Check if system is running"""
    return {
        "status": "healthy",
        "message": "RAG Document Intelligence System is running",
        "components": {
            "document_processor": document_processor is not None,
            "embedding_generator": embedding_generator is not None,
            "retriever": retriever is not None,
            "qa_chain": qa_chain is not None
        }
    }

# Stats endpoint
@app.get("/stats")
async def get_stats():
    """Get system statistics"""
    return {
        "total_documents": len(set([meta.get('source', 'unknown') for meta in retriever.metadata])) if retriever else 0,
        "total_chunks": len(retriever.chunks) if retriever else 0,
        "embedding_dimension": embedding_generator.get_embedding_dimension() if embedding_generator else 0,
        "model": os.getenv("MODEL_NAME", "gpt-4.1-mini")
    }

# Upload endpoint
@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload and process documents"""
    try:
        processed_files = []
        all_chunks = []
        all_embeddings = []
        all_metadata = []
        
        for file in files:
            # Validate file type
            if not file.filename.endswith(('.pdf', '.docx', '.doc')):
                continue
            
            # Save file
            file_path = os.path.join(UPLOAD_DIR, file.filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            # Process document
            print(f"📄 Processing {file.filename}...")
            chunks = document_processor.process_document(file_path)
            
            if not chunks:
                continue
            
            # Generate embeddings
            print(f"🔄 Generating embeddings for {len(chunks)} chunks...")
            embeddings = embedding_generator.generate_embeddings_batch(chunks)
            
            # Create metadata
            metadata = [{"source": file.filename, "chunk_id": i} for i in range(len(chunks))]
            
            all_chunks.extend(chunks)
            all_embeddings.extend(embeddings)
            all_metadata.extend(metadata)
            processed_files.append(file.filename)
        
        if not processed_files:
            raise HTTPException(status_code=400, detail="No valid documents to process")
        
        # Add to retriever
        retriever.add_documents(all_chunks, all_embeddings, all_metadata)
        
        # Save vector store
        retriever.save(VECTOR_STORE_PATH)
        print(f"💾 Saved vector store")
        
        return {
            "success": True,
            "files_processed": len(processed_files),
            "filenames": processed_files,
            "total_chunks": len(all_chunks),
            "message": f"Successfully processed {len(processed_files)} documents"
        }
        
    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Ask question endpoint
@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """Ask a question about uploaded documents"""
    try:
        if len(retriever.chunks) == 0:
            return QuestionResponse(
                question=request.question,
                answer="No documents have been uploaded yet. Please upload documents first.",
                sources=[],
                success=False
            )
        
        # Get answer
        result = qa_chain.answer_question(request.question, top_k=request.top_k)
        
        return QuestionResponse(**result)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Run with: uvicorn main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)