from flask import Flask, request, jsonify
import anthropic
import time
import os  # Add this import
from cache_manager import CacheManager
from dotenv import load_dotenv
load_dotenv()

app = Flask(__name__)

# Initialize cache
cache = CacheManager(max_size=2000, ttl_hours=24)

# Initialize Anthropic client - gets API key from environment
client = anthropic.Anthropic(
    api_key=os.environ.get("ANTHROPIC_API_KEY")
)
def call_llm(query):
    """Call the LLM API (simulated or real)"""
    start_time = time.time()
    
    # Real API call to Claude
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        messages=[{
            "role": "user",
            "content": f"You are a customer support chatbot. Answer this question concisely: {query}"
        }]
    )
    
    answer = message.content[0].text
    latency = (time.time() - start_time) * 1000
    
    return answer, latency

@app.route('/', methods=['POST'])
def query_endpoint():
    """Main query endpoint"""
    data = request.json
    query = data.get('query', '')
    
    if not query:
        return jsonify({'error': 'Query is required'}), 400
    
    # Try to get from cache
    cached_result = cache.get(query)
    
    if cached_result:
        # Cache hit!
        return jsonify(cached_result)
    
    # Cache miss - call LLM
    answer, latency = call_llm(query)
    
    # Store in cache for next time
    cache.set(query, answer)
    
    return jsonify({
        'answer': answer,
        'cached': False,
        'latency': round(latency, 2),
        'cacheKey': cache.get_cache_key(query)
    })

@app.route('/analytics', methods=['GET'])
def analytics_endpoint():
    """Get cache performance metrics"""
    return jsonify(cache.get_analytics())

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)