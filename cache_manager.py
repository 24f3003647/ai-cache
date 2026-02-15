import hashlib
import time
from datetime import datetime, timedelta
from sentence_transformers import SentenceTransformer
import numpy as np

class CacheManager:
    def __init__(self, max_size=2000, ttl_hours=24):
        # Store exact matches
        self.exact_cache = {}  # key: hash, value: {answer, timestamp, hits}
        
        # Store semantic matches
        self.semantic_cache = []  # list of {query, embedding, answer, timestamp, hits}
        
        # Cache configuration
        self.max_size = max_size
        self.ttl = timedelta(hours=ttl_hours)
        
        # Load embedding model for semantic similarity
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Analytics
        self.stats = {
            'total_requests': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'exact_hits': 0,
            'semantic_hits': 0
        }
    
    def normalize_query(self, query):
        """Normalize query: lowercase, strip whitespace"""
        return query.lower().strip()
    
    def get_cache_key(self, query):
        """Create hash for exact match caching"""
        normalized = self.normalize_query(query)
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def get_embedding(self, query):
        """Convert query to embedding vector"""
        return self.model.encode(query)
    
    def cosine_similarity(self, embedding1, embedding2):
        """Calculate similarity between two embeddings"""
        return np.dot(embedding1, embedding2) / (
            np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        )
    
    def is_expired(self, timestamp):
        """Check if cache entry is too old"""
        return datetime.now() - timestamp > self.ttl
    
    def evict_lru(self):
        """Remove least recently used entries if cache is full"""
        # Sort by last access time (hits count as proxy)
        if len(self.exact_cache) > self.max_size:
            # Sort by hits (ascending) and remove lowest
            sorted_items = sorted(
                self.exact_cache.items(),
                key=lambda x: x[1]['hits']
            )
            for key, _ in sorted_items[:len(sorted_items)//10]:  # Remove 10%
                del self.exact_cache[key]
        
        # Same for semantic cache
        if len(self.semantic_cache) > self.max_size // 2:
            self.semantic_cache.sort(key=lambda x: x['hits'])
            self.semantic_cache = self.semantic_cache[len(self.semantic_cache)//10:]
    
    def get(self, query):
        """Try to get answer from cache"""
        self.stats['total_requests'] += 1
        start_time = time.time()
        
        # Step 1: Try exact match
        cache_key = self.get_cache_key(query)
        if cache_key in self.exact_cache:
            entry = self.exact_cache[cache_key]
            
            # Check if expired
            if not self.is_expired(entry['timestamp']):
                entry['hits'] += 1
                entry['timestamp'] = datetime.now()  # Update for LRU
                self.stats['cache_hits'] += 1
                self.stats['exact_hits'] += 1
                
                latency = (time.time() - start_time) * 1000
                return {
                    'answer': entry['answer'],
                    'cached': True,
                    'cache_type': 'exact',
                    'latency': round(latency, 2),
                    'cacheKey': cache_key
                }
            else:
                # Expired - remove it
                del self.exact_cache[cache_key]
        
        # Step 2: Try semantic match
        query_embedding = self.get_embedding(query)
        
        for entry in self.semantic_cache:
            if self.is_expired(entry['timestamp']):
                continue
            
            similarity = self.cosine_similarity(query_embedding, entry['embedding'])
            
            if similarity > 0.95:  # Threshold for "similar enough"
                entry['hits'] += 1
                entry['timestamp'] = datetime.now()
                self.stats['cache_hits'] += 1
                self.stats['semantic_hits'] += 1
                
                latency = (time.time() - start_time) * 1000
                return {
                    'answer': entry['answer'],
                    'cached': True,
                    'cache_type': 'semantic',
                    'similarity': round(similarity, 3),
                    'latency': round(latency, 2),
                    'cacheKey': f"semantic_{similarity:.3f}"
                }
        
        # Cache miss
        self.stats['cache_misses'] += 1
        return None
    
    def set(self, query, answer):
        """Store answer in cache"""
        # Store in exact cache
        cache_key = self.get_cache_key(query)
        self.exact_cache[cache_key] = {
            'answer': answer,
            'timestamp': datetime.now(),
            'hits': 0
        }
        
        # Store in semantic cache
        embedding = self.get_embedding(query)
        self.semantic_cache.append({
            'query': query,
            'embedding': embedding,
            'answer': answer,
            'timestamp': datetime.now(),
            'hits': 0
        })
        
        # Check if we need to evict entries
        self.evict_lru()
    
    def get_analytics(self, model_cost_per_1m_tokens=0.60, avg_tokens_per_request=800):
        """Calculate cache performance metrics"""
        total = self.stats['total_requests']
        hits = self.stats['cache_hits']
        misses = self.stats['cache_misses']
        
        hit_rate = hits / total if total > 0 else 0
        
        # Cost calculation
        baseline_cost = (total * avg_tokens_per_request * model_cost_per_1m_tokens) / 1_000_000
        actual_cost = (misses * avg_tokens_per_request * model_cost_per_1m_tokens) / 1_000_000
        savings = baseline_cost - actual_cost
        savings_percent = (savings / baseline_cost * 100) if baseline_cost > 0 else 0
        
        return {
            'hitRate': round(hit_rate, 3),
            'totalRequests': total,
            'cacheHits': hits,
            'cacheMisses': misses,
            'exactHits': self.stats['exact_hits'],
            'semanticHits': self.stats['semantic_hits'],
            'cacheSize': len(self.exact_cache) + len(self.semantic_cache),
            'exactCacheSize': len(self.exact_cache),
            'semanticCacheSize': len(self.semantic_cache),
            'costSavings': round(savings, 2),
            'baselineCost': round(baseline_cost, 2),
            'actualCost': round(actual_cost, 2),
            'savingsPercent': round(savings_percent, 1),
            'strategies': [
                'exact match caching',
                'semantic similarity caching (threshold=0.95)',
                'LRU eviction policy',
                'TTL expiration (24 hours)',
                'query normalization'
            ]
        }