const express = require('express');
const multer = require('multer');
const path = require('path');
const fs = require('fs').promises;
const { ChromaClient } = require('chromadb');
const { HfInference } = require('@huggingface/inference');
const { GoogleGenerativeAI } = require('@google/generative-ai');
require('dotenv').config();

const app = express();
app.use(express.json());

// Configuration from .env
const HF_API_KEY = process.env.HF_API_KEY || '';
const EMBED_MODEL_NAME = process.env.EMBED_MODEL_NAME || 'sentence-transformers/all-MiniLM-L6-v2';
const GEMINI_API_KEY = process.env.GEMINI_API_KEY || '';
const LLM_MODEL_NAME = process.env.LLM_MODEL_NAME || 'gemini-2.5-flash';
const CHROMA_DB_HOST = process.env.CHROMA_DB_HOST || 'http://localhost:8000';
const RAG_DATA_DIR = process.env.RAG_DATA_DIR || './uploads';
const CHUNK_LENGTH = parseInt(process.env.CHUNK_LENGTH || '150');
const PORT = process.env.PORT || 3000;

// Initialize components
let hfClient = null;
let chromaClient = null;
let collection = null;
let genAI = null;

// Setup multer for file uploads
const storage = multer.diskStorage({
  destination: async (req, file, cb) => {
    await fs.mkdir(RAG_DATA_DIR, { recursive: true });
    cb(null, RAG_DATA_DIR);
  },
  filename: (req, file, cb) => {
    cb(null, file.originalname);
  }
});
const upload = multer({ storage });

// Initialize embedding model and ChromaDB
async function initializeComponents() {
  console.log('Initializing HuggingFace client...');
  
  if (!HF_API_KEY || HF_API_KEY === 'your_huggingface_api_key_here') {
    console.error('ERROR: HF_API_KEY not set in .env file');
    console.error('Get your free API key from: https://huggingface.co/settings/tokens');
    process.exit(1);
  }
  
  // Use the new router endpoint
  hfClient = new HfInference(HF_API_KEY, {
    baseUrl: 'https://router.huggingface.co'
  });
  console.log('✓ HuggingFace client initialized');
  
  console.log('Initializing ChromaDB...');
  try {
    chromaClient = new ChromaClient({ path: CHROMA_DB_HOST });
    
    collection = await chromaClient.getOrCreateCollection({
      name: 'rag_documents',
      metadata: { 'hnsw:space': 'cosine' }
    });
    console.log('✓ ChromaDB connected successfully!');
  } catch (error) {
    console.log('⚠ ChromaDB server not running, using in-memory storage fallback');
    console.log('  To use ChromaDB, run: docker run -p 8000:8000 chromadb/chroma');
    global.inMemoryStore = {
      documents: [],
      embeddings: [],
      ids: [],
      metadatas: []
    };
  }
  
  console.log('Initializing Gemini AI...');
  genAI = new GoogleGenerativeAI(GEMINI_API_KEY);
  console.log('✓ Gemini AI initialized');
  
  console.log('\n=== Configuration ===');
  console.log(`Embedding model: ${EMBED_MODEL_NAME}`);
  console.log(`LLM model: ${LLM_MODEL_NAME}`);
  console.log(`Chunk length: ${CHUNK_LENGTH} characters`);
  console.log(`Data directory: ${RAG_DATA_DIR}`);
  console.log('====================\n');
}

// Semantic chunking function
function semanticChunk(text, chunkLength) {
  const paragraphs = text.split(/\n\n+/);
  const chunks = [];
  let currentChunk = '';
  
  for (const para of paragraphs) {
    const sentences = para.match(/[^.!?]+[.!?]+/g) || [para];
    
    for (const sentence of sentences) {
      if (currentChunk.length + sentence.length > chunkLength && currentChunk) {
        chunks.push(currentChunk.trim());
        currentChunk = sentence + ' ';
      } else {
        currentChunk += sentence + ' ';
      }
    }
  }
  
  if (currentChunk.trim()) {
    chunks.push(currentChunk.trim());
  }
  
  return chunks.filter(chunk => chunk.length > 0);
}

// Generate embeddings using HuggingFace Inference API
async function generateEmbeddings(texts) {
  const embeddings = [];
  
  for (const text of texts) {
    try {
      const embedding = await hfClient.featureExtraction({
        model: EMBED_MODEL_NAME,
        inputs: text
      });
      embeddings.push(Array.from(embedding));
    } catch (error) {
      console.error('Embedding generation error:', error.message);
      throw new Error(`Failed to generate embedding: ${error.message}`);
    }
  }
  
  return embeddings;
}

// In-memory search fallback using cosine similarity
function cosineSimilarity(a, b) {
  let dotProduct = 0;
  let normA = 0;
  let normB = 0;
  
  for (let i = 0; i < a.length; i++) {
    dotProduct += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  
  return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

function searchInMemory(queryEmbedding, topK) {
  const store = global.inMemoryStore;
  
  if (!store || store.embeddings.length === 0) {
    return { documents: [[]], metadatas: [[]], ids: [[]] };
  }
  
  // Calculate similarities
  const similarities = store.embeddings.map((embedding, idx) => ({
    similarity: cosineSimilarity(queryEmbedding, embedding),
    index: idx
  }));
  
  // Sort by similarity and get top K
  similarities.sort((a, b) => b.similarity - a.similarity);
  const topResults = similarities.slice(0, Math.min(topK, similarities.length));
  
  // Format results like ChromaDB
  return {
    documents: [topResults.map(r => store.documents[r.index])],
    metadatas: [topResults.map(r => store.metadatas[r.index])],
    ids: [topResults.map(r => store.ids[r.index])]
  };
}

// Health check endpoint
app.get('/health', (req, res) => {
  res.json({ status: 'ok', message: 'RAG system is running' });
});

// Upload endpoint
app.post('/upload', upload.array('files'), async (req, res) => {
  try {
    if (!req.files || req.files.length === 0) {
      return res.status(400).json({ error: 'No files uploaded' });
    }
    
    const processedFiles = [];
    
    for (const file of req.files) {
      const filePath = path.join(RAG_DATA_DIR, file.filename);
      const text = await fs.readFile(filePath, 'utf-8');
      
      // Perform semantic chunking
      const chunks = semanticChunk(text, CHUNK_LENGTH);
      
      // Generate embeddings
      console.log(`Generating embeddings for ${file.filename}...`);
      const embeddings = await generateEmbeddings(chunks);
      
      // Prepare data for ChromaDB
      const ids = chunks.map((_, i) => `${file.filename}_chunk_${i}`);
      const metadatas = chunks.map((_, i) => ({
        filename: file.filename,
        chunk_index: i
      }));
      
      // Add to ChromaDB or in-memory store
      if (collection) {
        await collection.add({
          ids,
          embeddings,
          documents: chunks,
          metadatas
        });
      } else {
        // In-memory fallback
        global.inMemoryStore.ids.push(...ids);
        global.inMemoryStore.embeddings.push(...embeddings);
        global.inMemoryStore.documents.push(...chunks);
        global.inMemoryStore.metadatas.push(...metadatas);
      }
      
      processedFiles.push({
        filename: file.filename,
        chunks: chunks.length,
        status: 'success'
      });
    }
    
    res.json({
      message: 'Files uploaded and processed successfully',
      files: processedFiles
    });
  } catch (error) {
    console.error('Upload error:', error);
    res.status(500).json({ error: `Error processing files: ${error.message}` });
  }
});

// Chat endpoint
app.post('/chat', async (req, res) => {
  try {
    const { query } = req.body;
    
    if (!query) {
      return res.status(400).json({ error: 'Query is required' });
    }
    
    // Generate query embedding
    console.log('Generating query embedding...');
    const queryEmbedding = await generateEmbeddings([query]);
    
    // Retrieve relevant chunks from ChromaDB or in-memory store
    console.log('Searching for relevant context...');
    let results;
    
    if (collection) {
      results = await collection.query({
        queryEmbeddings: queryEmbedding,
        nResults: 5
      });
    } else {
      // In-memory fallback: Simple cosine similarity search
      results = searchInMemory(queryEmbedding[0], 5);
    }
    
    let context = 'No relevant context found.';
    let contextUsed = 0;
    
    if (results && results.documents && results.documents[0] && results.documents[0].length > 0) {
      context = results.documents[0].join('\n\n');
      contextUsed = results.documents[0].length;
    }
    
    // Prepare prompt for Gemini
    const prompt = `You are a helpful assistant. Answer the user's question based on the provided context.

Context:
${context}

Question: ${query}

Answer: Provide a clear, accurate answer based on the context above. If the context doesn't contain relevant information, say so.`;
    
    // Generate response using Gemini
    console.log('Generating response with Gemini...');
    const model = genAI.getGenerativeModel({ model: LLM_MODEL_NAME });
    const result = await model.generateContent(prompt);
    const response = await result.response;
    const answer = response.text();
    
    res.json({
      query,
      answer,
      context_used: contextUsed
    });
  } catch (error) {
    console.error('Chat error:', error);
    res.status(500).json({ error: `Error processing query: ${error.message}` });
  }
});

// Start server
async function startServer() {
  try {
    await initializeComponents();
    
    app.listen(PORT, () => {
      console.log(`Server running on port ${PORT}`);
      console.log(`Health check: http://localhost:${PORT}/health`);
      console.log(`Upload endpoint: POST http://localhost:${PORT}/upload`);
      console.log(`Chat endpoint: POST http://localhost:${PORT}/chat`);
    });
  } catch (error) {
    console.error('Failed to start server:', error);
    process.exit(1);
  }
}

startServer();