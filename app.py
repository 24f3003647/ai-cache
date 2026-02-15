from flask import Flask, request, jsonify
import anthropic
import time
import os
from dotenv import load_dotenv
from cache_manager import CacheManager

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Initialize cache
cache = CacheManager(max_size=2000, ttl_hours=24)

# Initialize Anthropic client
api_key = os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise ValueError("ANTHROPIC_API_KEY environment variable is not set!")

client = anthropic.Anthropic(api_key=api_key)

def call_llm(query):
    """Call the LLM API"""
    start_time = time.time()
    
    try:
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
    
    except Exception as e:
        print(f"Error calling LLM: {e}")
        raise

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
        return jsonify(cached_result)
    
    # Cache miss - call LLM
    try:
        answer, latency = call_llm(query)
    except Exception as e:
        return jsonify({'error': 'Failed to get response from LLM', 'details': str(e)}), 500
    
    # Store in cache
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
    return jsonify({
        'status': 'healthy', 
        'api_key_set': bool(api_key),
        'cache_size': len(cache.exact_cache) + len(cache.semantic_cache)
    })

if __name__ == '__main__':
    # Use PORT from environment variable (Render provides this)
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
