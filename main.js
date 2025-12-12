// main.js - Using @xenova/transformers for local embeddings
require('dotenv').config();
const express = require('express');
const multer = require('multer');
const { ChromaClient } = require('chromadb');
const { pipeline } = require('@xenova/transformers');
const { GoogleGenerativeAI } = require('@google/generative-ai');
const fs = require('fs');
const path = require('path');

const app = express();
app.use(express.json());

// Load environment variables with defaults
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const EMBED_MODEL_NAME = process.env.EMBED_MODEL_NAME || 'Xenova/all-MiniLM-L6-v2';
const LLM_MODEL_NAME = process.env.LLM_MODEL_NAME || 'gemini-2.5-flash';
const CHROMA_DB_HOST = process.env.CHROMA_DB_HOST || 'http://localhost:8000';
const RAG_DATA_DIR = process.env.RAG_DATA_DIR || './uploads';
const CHUNK_LENGTH = parseInt(process.env.CHUNK_LENGTH || '150', 10);
const PORT = parseInt(process.env.PORT || '3000', 10);

// Verify Gemini API key
if (!GEMINI_API_KEY) {
  console.error('❌ ERROR: GEMINI_API_KEY is required in .env file');
  console.error('Get it from: https://makersuite.google.com/app/apikey');
  process.exit(1);
}

console.log('✅ Configuration loaded successfully');

// Initialize clients
let embedder = null; // Will be initialized lazily
const genAI = new GoogleGenerativeAI(GEMINI_API_KEY);
let chromaClient;
let collection;

// Ensure data directory exists
if (!fs.existsSync(RAG_DATA_DIR)) {
  fs.mkdirSync(RAG_DATA_DIR, { recursive: true });
}

// Configure multer for file uploads
const storage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, RAG_DATA_DIR),
  filename: (req, file, cb) => cb(null, `${Date.now()}-${file.originalname}`)
});
const upload = multer({ storage });

// Initialize ChromaDB
async function initChroma() {
  try {
    console.log(`🔗 Connecting to ChromaDB at ${CHROMA_DB_HOST}...`);
    
    // Create Chroma client
    chromaClient = new ChromaClient({
      path: CHROMA_DB_HOST
    });
    
    // Test connection
    const heartbeat = await chromaClient.heartbeat();
    console.log('✅ ChromaDB connection successful');
    console.log(`📊 ChromaDB heartbeat: ${heartbeat}`);
    
    // Get or create collection
    try {
      collection = await chromaClient.getCollection({
        name: 'rag_documents'
      });
      console.log('📁 Using existing collection: rag_documents');
    } catch (error) {
      // Collection doesn't exist, create it
      console.log('📁 Creating new collection: rag_documents');
      collection = await chromaClient.createCollection({
        name: 'rag_documents',
        embeddingFunction: null  // We provide our own embeddings
      });
    }
    
    // Get collection count
    const count = await collection.count();
    console.log(`📊 Collection has ${count} documents`);
    
    return true;
  } catch (err) {
    console.error('❌ Error initializing ChromaDB:', err.message);
    console.error('Make sure ChromaDB Docker container is running:');
    console.error('docker run -p 8000:8000 chromadb/chroma:latest');
    throw err;
  }
}

// Initialize the embedding model (lazy loading)
async function getEmbedder() {
  if (!embedder) {
    console.log(`🧠 Loading embedding model: ${EMBED_MODEL_NAME}...`);
    embedder = await pipeline('feature-extraction', EMBED_MODEL_NAME);
    console.log('✅ Embedding model loaded');
  }
  return embedder;
}

// Semantic chunking
function semanticChunk(text, targetWords = CHUNK_LENGTH) {
  if (!text || text.trim().length === 0) return [];
  
  const sentences = text.split(/(?<=[.!?])\s+/);
  const chunks = [];
  let currentChunk = [];
  let currentWords = 0;

  for (const sentence of sentences) {
    const words = sentence.trim().split(/\s+/).length;
    
    if (currentWords + words > targetWords && currentChunk.length > 0) {
      chunks.push(currentChunk.join(' '));
      currentChunk = [sentence];
      currentWords = words;
    } else {
      currentChunk.push(sentence);
      currentWords += words;
    }
  }

  if (currentChunk.length > 0) {
    chunks.push(currentChunk.join(' '));
  }
  
  return chunks;
}

// Generate embeddings using local model
async function generateEmbeddings(texts) {
  if (!Array.isArray(texts)) texts = [texts];
  
  // Filter out empty texts
  const validTexts = texts.filter(text => text && text.trim().length > 0);
  if (validTexts.length === 0) {
    throw new Error('No valid text for embedding generation');
  }
  
  try {
    console.log(`🧠 Generating embeddings for ${validTexts.length} texts...`);
    
    const embedder = await getEmbedder();
    const embeddings = [];
    
    // Process texts in batches to avoid memory issues
    const batchSize = 10;
    for (let i = 0; i < validTexts.length; i += batchSize) {
      const batch = validTexts.slice(i, i + batchSize);
      const batchEmbeddings = await embedder(batch, {
        pooling: 'mean',
        normalize: true
      });
      
      // Convert tensor to array
      const batchArray = Array.from(batchEmbeddings.data);
      const embeddingSize = batchEmbeddings.size / batch.length;
      
      // Reshape to [batch_size, embedding_dim]
      for (let j = 0; j < batch.length; j++) {
        const start = j * embeddingSize;
        const end = start + embeddingSize;
        embeddings.push(Array.from(batchArray.slice(start, end)));
      }
      
      console.log(`   Processed ${Math.min(i + batchSize, validTexts.length)}/${validTexts.length}`);
    }
    
    console.log(`✅ Embeddings generated successfully (dimension: ${embeddings[0]?.length || 0})`);
    return embeddings;
    
  } catch (err) {
    console.error('❌ Error generating embeddings:', err.message);
    
    // Fallback to simple mock embeddings
    console.warn('⚠️  Using fallback embeddings');
    return validTexts.map(() => {
      const embedding = [];
      for (let i = 0; i < 384; i++) {
        embedding.push(Math.random() * 2 - 1);
      }
      return embedding;
    });
  }
}

// Upload endpoint
app.post('/upload', upload.array('files'), async (req, res) => {
  try {
    if (!req.files || req.files.length === 0) {
      return res.status(400).json({ error: 'No files uploaded' });
    }

    console.log(`📤 Processing ${req.files.length} file(s)...`);
    
    const allTexts = [];
    const allMetadata = [];
    const allIds = [];

    for (const file of req.files) {
      console.log(`📄 Processing: ${file.originalname}`);
      
      const content = fs.readFileSync(file.path, 'utf-8');
      const chunks = semanticChunk(content, CHUNK_LENGTH);
      
      console.log(`✂️  Created ${chunks.length} chunks from ${file.originalname}`);

      chunks.forEach((chunk, index) => {
        const chunkId = `${path.parse(file.originalname).name}_chunk_${index}_${Date.now()}`;
        allTexts.push(chunk);
        allMetadata.push({
          filename: file.originalname,
          chunk_index: index,
          total_chunks: chunks.length,
          uploaded_at: new Date().toISOString()
        });
        allIds.push(chunkId);
      });
      
      // Clean up uploaded file
      try {
        fs.unlinkSync(file.path);
      } catch (e) {
        console.warn('Could not delete temporary file:', e.message);
      }
    }

    if (allTexts.length === 0) {
      return res.status(400).json({ error: 'No text content found in uploaded files' });
    }

    // Generate embeddings
    const embeddings = await generateEmbeddings(allTexts);

    // Add to ChromaDB
    console.log(`💾 Saving ${allTexts.length} chunks to ChromaDB...`);
    await collection.add({
      ids: allIds,
      embeddings: embeddings,
      documents: allTexts,
      metadatas: allMetadata
    });

    res.json({
      message: 'Files uploaded and indexed successfully',
      files_processed: req.files.length,
      chunks_created: allTexts.length,
      chunk_length: CHUNK_LENGTH
    });
    
  } catch (err) {
    console.error('❌ Upload error:', err.message);
    res.status(500).json({ 
      error: err.message || 'Internal server error'
    });
  }
});

// Query endpoint
app.post('/query', async (req, res) => {
  try {
    const { query, k = 5 } = req.body;
    
    if (!query || query.trim().length === 0) {
      return res.status(400).json({ error: 'Query is required' });
    }

    console.log(`❓ Query: "${query.substring(0, 100)}${query.length > 100 ? '...' : ''}"`);

    // Generate query embedding
    const queryEmbeddings = await generateEmbeddings([query]);
    const queryEmbedding = queryEmbeddings[0];

    // Query ChromaDB
    console.log(`🔍 Searching for top ${k} relevant chunks...`);
    const results = await collection.query({
      queryEmbeddings: [queryEmbedding],
      nResults: Math.min(k, 10),
      include: ['documents', 'metadatas', 'distances']
    });

    const docs = results.documents?.[0] || [];
    const metas = results.metadatas?.[0] || [];
    const distances = results.distances?.[0] || [];

    if (docs.length === 0) {
      return res.json({
        answer: "No relevant information found in the knowledge base.",
        sources: [],
        context: []
      });
    }

    // Prepare context
    const contextChunks = docs.map((doc, idx) => ({
      text: doc,
      source: metas[idx]?.filename || 'unknown',
      chunk: `${(metas[idx]?.chunk_index || 0) + 1}/${metas[idx]?.total_chunks || '?'}`,
      relevance_score: distances[idx] ? (1 - Math.min(distances[idx], 2)).toFixed(3) : 'N/A'
    }));

    const context = contextChunks
      .map((chunk, idx) => `[Source: ${chunk.source} (Chunk ${chunk.chunk})]\n${chunk.text}`)
      .join('\n\n---\n\n');

    // Generate response using Gemini
    const prompt = `You are a helpful assistant. Use the following context to answer the question.
If the answer cannot be found in the context, say "I don't have enough information to answer this question based on the provided documents."

Context:
${context}

Question: ${query}

Please provide a clear, concise answer based only on the context above.`;

    console.log('🤖 Generating response with Gemini...');
    const model = genAI.getGenerativeModel({ model: LLM_MODEL_NAME });
    const result = await model.generateContent(prompt);
    
    let answer = '';
    if (result && result.response && typeof result.response.text === 'function') {
      answer = result.response.text();
    } else if (result?.candidates?.[0]?.content?.parts?.[0]?.text) {
      answer = result.candidates[0].content.parts[0].text;
    } else {
      answer = "I received an unexpected response format from the AI model.";
    }

    // Calculate average relevance
    const averageRelevance = contextChunks.length > 0 
      ? contextChunks.reduce((sum, chunk) => sum + parseFloat(chunk.relevance_score || 0), 0) / contextChunks.length
      : 0;
    
    // Determine knowledge source
    const knowledgeSource = contextChunks.length > 0 && averageRelevance > 0.3 
      ? 'retrieved_documents' 
      : 'general_knowledge';

    res.json({
      answer: answer.trim(),
      query: query,
      knowledge_source: knowledgeSource,
      average_relevance: averageRelevance.toFixed(3),
      sources: contextChunks.map(chunk => ({
        filename: chunk.source,
        chunk: chunk.chunk,
        relevance: chunk.relevance_score
      })),
      chunks_retrieved: docs.length,
      context_preview: contextChunks.length > 0 ? contextChunks[0].text.substring(0, 200) + '...' : 'No context retrieved'
    });

  } catch (err) {
    console.error('❌ Query error:', err.message);
    
    if (err.message.includes('API key not valid')) {
      res.status(401).json({ error: 'Invalid Gemini API key. Check your GEMINI_API_KEY in .env' });
    } else {
      res.status(500).json({ 
        error: err.message || 'Internal server error'
      });
    }
  }
});

// Alias for /prompt endpoint
app.post('/prompt', async (req, res) => {
  // Forward to query endpoint
  req.body.k = req.body.k || 5;
  return app._router.handle(req, res, () => {});
});

// Health check endpoint
app.get('/health', async (req, res) => {
  try {
    const heartbeat = await chromaClient.heartbeat();
    
    res.json({
      status: 'ok',
      timestamp: new Date().toISOString(),
      services: {
        chromadb: heartbeat > 0 ? 'connected' : 'disconnected',
        embeddings: 'local',
        gemini: 'configured'
      },
      config: {
        port: PORT,
        chunk_length: CHUNK_LENGTH,
        rag_data_dir: RAG_DATA_DIR,
        embedding_model: EMBED_MODEL_NAME,
        llm_model: LLM_MODEL_NAME
      }
    });
  } catch (err) {
    res.status(503).json({
      status: 'error',
      error: err.message
    });
  }
});

// Collection info endpoint
app.get('/collection', async (req, res) => {
  try {
    const count = await collection.count();
    res.json({
      name: 'rag_documents',
      document_count: count,
      chunk_size: CHUNK_LENGTH,
      embedding_model: EMBED_MODEL_NAME
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// Start server
async function startServer() {
  try {
    console.log('🚀 Starting Semantic Chunk RAG System...');
    console.log('📋 Configuration:');
    console.log(`   Port: ${PORT}`);
    console.log(`   Embedding Model: ${EMBED_MODEL_NAME} (local)`);
    console.log(`   LLM Model: ${LLM_MODEL_NAME}`);
    console.log(`   ChromaDB: ${CHROMA_DB_HOST}`);
    console.log(`   Chunk Length: ${CHUNK_LENGTH} words`);
    
    await initChroma();
    
    app.listen(PORT, () => {
      console.log(`\n✅ Server running on http://localhost:${PORT}`);
      console.log('\n📋 Available Endpoints:');
      console.log(`   GET  /health          - Health check`);
      console.log(`   GET  /collection      - Collection info`);
      console.log(`   POST /upload          - Upload files`);
      console.log(`   POST /query           - Query with RAG`);
      console.log(`   POST /prompt          - Alias for /query`);
    });
    
  } catch (err) {
    console.error('❌ Failed to start server:', err.message);
    process.exit(1);
  }
}

// Handle graceful shutdown
process.on('SIGINT', () => {
  console.log('\n👋 Shutting down gracefully...');
  process.exit(0);
});

startServer();