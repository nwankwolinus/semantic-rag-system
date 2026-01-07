// test.js
const fs = require('fs');
const https = require('https');
const http = require('http');

// Helper function to make multipart/form-data request
function uploadFile(filepath) {
  return new Promise((resolve, reject) => {
    const boundary = '----WebKitFormBoundary' + Math.random().toString(36).substr(2);
    const filename = 'test.txt';
    const fileContent = fs.readFileSync(filepath);
    
    const formData = [
      `------${boundary}`,
      `Content-Disposition: form-data; name="files"; filename="${filename}"`,
      'Content-Type: text/plain',
      '',
      fileContent.toString(),
      `------${boundary}--`
    ].join('\r\n');

    const options = {
      hostname: 'localhost',
      port: 3000,
      path: '/upload',
      method: 'POST',
      headers: {
        'Content-Type': `multipart/form-data; boundary=----${boundary}`,
        'Content-Length': Buffer.byteLength(formData)
      }
    };

    const req = http.request(options, (res) => {
      let data = '';
      res.on('data', (chunk) => data += chunk);
      res.on('end', () => {
        try {
          resolve(JSON.parse(data));
        } catch (e) {
          reject(new Error('Invalid JSON response: ' + data));
        }
      });
    });

    req.on('error', reject);
    req.write(formData);
    req.end();
  });
}

async function testRAG() {
  try {
    // 1. Test health
    console.log('=== Testing Health Endpoint ===');
    let response = await fetch('http://localhost:3000/health');
    let data = await response.json();
    console.log('✓ Health:', data);

    // 2. Create test file
    console.log('\n=== Creating Test File ===');
    const testContent = `Artificial Intelligence and Machine Learning

Artificial intelligence (AI) is transforming many industries. Machine learning is a subset of AI that enables computers to learn from data without being explicitly programmed.

Deep learning uses neural networks with multiple layers to process complex patterns. Natural language processing helps computers understand human language.

Applications of AI include image recognition, speech recognition, autonomous vehicles, and recommendation systems. The field continues to evolve rapidly.`;
    
    fs.writeFileSync('test.txt', testContent);
    console.log('✓ Created test.txt');

    // 3. Upload file
    console.log('\n=== Uploading File ===');
    const uploadData = await uploadFile('test.txt');
    console.log('✓ Upload result:', JSON.stringify(uploadData, null, 2));

    // 4. Wait a moment for processing
    await new Promise(resolve => setTimeout(resolve, 1000));

    // 5. Query the system
    console.log('\n=== Testing Chat Endpoint ===');
    const queries = [
      'What is this document about?',
      'What are some applications of AI?',
      'Tell me about machine learning'
    ];

    for (const query of queries) {
      console.log(`\nQuery: "${query}"`);
      const chatResponse = await fetch('http://localhost:3000/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query })
      });
      
      const chatData = await chatResponse.json();
      
      if (chatData.error) {
        console.log('✗ Error:', chatData.error);
      } else {
        console.log('✓ Answer:', chatData.answer);
        console.log('  Context chunks used:', chatData.context_used);
      }
    }

    console.log('\n=== All Tests Complete ===');
  } catch (error) {
    console.error('Test failed:', error.message);
    console.error(error.stack);
  }
}

testRAG();