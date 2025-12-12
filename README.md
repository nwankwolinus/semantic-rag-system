# Semantic Chunk RAG System

A complete Retrieval-Augmented Generation (RAG) system with semantic chunking, HuggingFace embeddings, ChromaDB vector storage, and Gemini 2.5 Flash LLM for intelligent document querying and问答.

## 🚀 Features

- **Semantic Chunking**: Intelligent sentence-based document segmentation with configurable chunk size
- **HuggingFace Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` for high-quality text embeddings
- **ChromaDB Vector Storage**: Efficient vector similarity search with cosine distance metrics
- **Gemini 2.5 Flash LLM**: State-of-the-art language model for context-aware response generation
- **RESTful API**: Full-featured HTTP API for document management and querying
- **Environment Configuration**: All parameters configurable via environment variables
- **Source Attribution**: Tracks which document chunks inform each response
- **Health Monitoring**: Comprehensive system status and service health checks

## 📋 Prerequisites

- **Node.js** >= 18.0.0
- **Docker** (for running ChromaDB)
- **HuggingFace API Key** ([Get one here](https://huggingface.co/settings/tokens))
- **Google Gemini API Key** ([Get one here](https://makersuite.google.com/app/apikey))

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Semantic-Chunk-RAG-System
   ```

2. **Install dependencies**
   ```bash
   npm install --legacy-peer-deps
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` file with your API keys and configuration:
   ```env
   # REQUIRED: Your API Keys
   HF_API_KEY=your_huggingface_api_key_here
   GEMINI_API_KEY=your_gemini_api_key_here
   
   # OPTIONAL: Configuration with defaults
   EMBED_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
   LLM_MODEL_NAME=gemini-2.5-flash
   CHROMA_DB_HOST=http://localhost:8000
   RAG_DATA_DIR=./uploads
   CHUNK_LENGTH=150
   PORT=3000
   ```

4. **Start ChromaDB** (in a separate terminal)
   ```bash
   docker run -p 8000:8000 chromadb/chroma:latest
   ```

5. **Start the RAG server**
   ```bash
   npm start
   # or
   node main.js
   ```

## 📡 API Endpoints

### `GET /health`
**Health Check**
- Returns system status and service connectivity
- **Response**:
  ```json
  {
    "status": "ok",
    "timestamp": "2024-01-01T12:00:00.000Z",
    "services": {
      "chromadb": "connected",
      "huggingface": "configured",
      "gemini": "configured"
    },
    "config": {
      "port": 3000,
      "chunk_length": 150,
      "rag_data_dir": "./uploads",
      "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
      "llm_model": "gemini-2.5-flash"
    }
  }
  ```

### `GET /collection`
**Collection Information**
- Returns details about the vector database collection
- **Response**:
  ```json
  {
    "name": "rag_documents",
    "document_count": 5,
    "chunk_size": 150,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"
  }
  ```

### `POST /upload`
**Upload and Index Documents**
- Upload one or multiple text files for indexing
- **Content-Type**: `multipart/form-data`
- **Parameters**: `files` (array of files)
- **Response**:
  ```json
  {
    "message": "Files uploaded and indexed successfully",
    "files_processed": 2,
    "chunks_created": 8,
    "chunk_length": 150
  }
  ```

### `POST /query`
**Query the RAG System**
- Query the knowledge base with natural language questions
- **Content-Type**: `application/json`
- **Request Body**:
  ```json
  {
    "query": "What is artificial intelligence?",
    "k": 5
  }
  ```
- **Parameters**:
  - `query` (required): The question to ask
  - `k` (optional, default=5): Number of relevant chunks to retrieve

- **Response**:
  ```json
  {
    "answer": "Artificial Intelligence (AI) is the simulation of human intelligence processes by machines...",
    "query": "What is artificial intelligence?",
    "knowledge_source": "retrieved_documents",
    "average_relevance": 0.845,
    "sources": [
      {
        "filename": "ai_concepts.txt",
        "chunk": "1/3",
        "relevance": "0.912"
      },
      {
        "filename": "ai_basics.txt",
        "chunk": "2/5",
        "relevance": "0.778"
      }
    ],
    "chunks_retrieved": 2,
    "context_preview": "Artificial Intelligence (AI) refers to the simulation of human intelligence..."
  }
  ```

### `POST /prompt`
**Alias for /query**
- Same functionality as `/query` endpoint

## 🧩 System Architecture

```
┌─────────────────┐    ┌─────────────────────┐    ┌─────────────────┐
│   File Upload   │───▶│  Semantic Chunking  │───▶│   Text Chunks   │
└─────────────────┘    └─────────────────────┘    └─────────────────┘
                                                           │
                                                           ▼
┌─────────────────┐    ┌─────────────────────┐    ┌─────────────────┐
│  User Query     │───▶│  Query Embedding    │    │  Document       │
└─────────────────┘    └─────────────────────┘    │  Embeddings     │
         │                                           └─────────────────┘
         │                                                    │
         ▼                                                    ▼
┌─────────────────┐    ┌─────────────────────┐    ┌─────────────────┐
│  Response       │◀───│  LLM Generation     │◀───│  Relevant       │
│  Generation     │    │  (Gemini 2.5 Flash) │    │  Chunks         │
└─────────────────┘    └─────────────────────┘    └─────────────────┘
         │                                                    ▲
         │                                                    │
         └────────────────────────────────────────────────────┘
                         Vector Similarity Search
                           (ChromaDB + Cosine)
```

## ⚙️ Configuration

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `HF_API_KEY` | Yes | - | HuggingFace API key for embeddings |
| `GEMINI_API_KEY` | Yes | - | Google Gemini API key for generation |
| `EMBED_MODEL_NAME` | No | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `LLM_MODEL_NAME` | No | `gemini-2.5-flash` | Gemini model for generation |
| `CHROMA_DB_HOST` | No | `http://localhost:8000` | ChromaDB server URL (use `embedded` for local) |
| `RAG_DATA_DIR` | No | `./uploads` | Directory for uploaded files |
| `CHUNK_LENGTH` | No | `150` | Target words per semantic chunk |
| `PORT` | No | `3000` | Server port number |

### Semantic Chunking

The system uses sentence-aware chunking that:
- Splits text at sentence boundaries (., !, ?)
- Groups sentences into chunks of approximately `CHUNK_LENGTH` words
- Preserves semantic coherence within chunks
- Handles edge cases like abbreviations and decimal numbers

## 🧪 Usage Examples

### Using cURL

**Upload documents:**
```bash
curl -X POST -F "files=@document1.txt" -F "files=@document2.txt" http://localhost:3000/upload
```

**Query the system:**
```bash
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{"query":"What are the applications of machine learning?", "k": 3}' \
  http://localhost:3000/query
```

### Using PowerShell

**Upload document:**
```powershell
curl.exe -X POST -F "files=@ai_concepts.txt" http://localhost:3000/upload
```

**Query the system:**
```powershell
$body = @{
    query = "What is artificial intelligence?"
    k = 5
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:3000/query" -Method POST -Body $body -ContentType "application/json"
```

### Using JavaScript/Node.js

```javascript
// Upload files
const formData = new FormData();
formData.append('files', fileBlob, 'document.txt');

const uploadResponse = await fetch('http://localhost:3000/upload', {
  method: 'POST',
  body: formData
});

// Query the system
const queryResponse = await fetch('http://localhost:3000/query', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    query: 'What are the ethical considerations for AI?',
    k: 3
  })
});
```

## 🐛 Troubleshooting

### Common Issues

1. **"HF_API_KEY not set" error**
   - Ensure your `.env` file contains a valid HuggingFace API key
   - Verify the key has appropriate permissions

2. **ChromaDB connection failed**
   - Make sure Docker is running: `docker --version`
   - Start ChromaDB: `docker run -p 8000:8000 chromadb/chroma:latest`
   - Check if port 8000 is available

3. **Upload returns "No valid text for embedding generation"**
   - Ensure uploaded files contain text (not binary files)
   - Check file encoding (UTF-8 recommended)

4. **Query returns "I don't have enough information"**
   - This is expected behavior when no relevant content is found
   - Upload documents containing relevant information
   - Try different query formulations

### Logs and Monitoring

Check server logs for:
- Embedding generation status
- ChromaDB connection health
- Query processing details
- API response times

## 📊 Performance Considerations

- **Chunk Size**: Smaller chunks (100-200 words) work best for precise retrieval
- **Embedding Model**: `all-MiniLM-L6-v2` provides good balance of speed and accuracy
- **Retrieval Count**: `k=3-5` usually optimal for most queries
- **Batch Processing**: The system processes embeddings in batches for efficiency

## 🔧 Development

### Running in Development Mode
```bash
npm run dev
```

### Project Structure
```
Semantic-Chunk-RAG-System/
├── main.js                 # Main application file
├── package.json           # Dependencies and scripts
├── .env.example          # Environment variables template
├── .env                  # Environment variables (create this)
├── uploads/              # Uploaded files directory
└── README.md             # This file
```

### Key Components
1. **Semantic Chunking** (`semanticChunk` function) - Document segmentation
2. **Embedding Generation** (`generateEmbeddings` function) - HuggingFace API calls
3. **ChromaDB Management** (`initChroma` function) - Vector database operations
4. **RAG Query Pipeline** (`/query` endpoint) - End-to-end retrieval and generation
5. **File Management** (`/upload` endpoint) - Document ingestion

## 📄 License

This project is for educational purposes. Ensure you comply with the terms of service for:
- [HuggingFace](https://huggingface.co/terms)
- [Google Gemini API](https://ai.google.dev/terms)
- [ChromaDB](https://docs.trychroma.com/terms)

## 🙏 Acknowledgments

- [HuggingFace](https://huggingface.co/) for the embedding models
- [Google AI](https://ai.google.dev/) for Gemini API
- [ChromaDB](https://www.trychroma.com/) for vector storage
- The open-source community for various libraries and tools

## 📞 Support

For issues and questions:
1. Check the troubleshooting section above
2. Verify all API keys are valid and have necessary permissions
3. Ensure all services are running (ChromaDB via Docker)
4. Check server logs for detailed error messages

---

**Happy Querying!** 🚀