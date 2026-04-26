# KeaBuilder / VARYNT – AI Engineer Assessment
**Nitin Rawat** · nitinrawat2066@gmail.com

## Systems implemented

| Module | File | Run command |
|---|---|---|
| Lead Engine | `lead-engine/lead_engine.py` | `python lead_engine.py` |
| Media Router | `media-router/media_router.py` | `python media_router.py` |
| Fallback System | `fallback-system/fallback.py` | `python fallback.py` |
| Asset Similarity | `similarity-search/asset_search.py` | `python asset_search.py` |

## Quick start

```bash
pip install anthropic fastapi uvicorn
export ANTHROPIC_API_KEY=sk-...

# Lead engine (calls Claude API)
python lead-engine/lead_engine.py

# All others run without API keys
python media-router/media_router.py
python fallback-system/fallback.py
python similarity-search/asset_search.py
```

## Module summaries

### Q1 – Lead Engine
- Classifies leads as HOT / WARM / COLD via Claude prompt
- Generates personalised follow-up messages
- Handles unclear/incomplete fields via inference sub-prompt
- Full input → output JSON pipeline

### Q2 – Media Router
- Routes image / video / voice to correct provider
- Async job queue with status tracking
- Quality flag (fast / standard / premium) → provider selection
- Simulated provider adapters (swap in real SDK calls)

### Q3 – LoRA Integration (design + code pattern)
- LoRA registry schema
- Inference pipeline: base SDXL + load_lora_weights + trigger token
- Training flow: user uploads photos → training job → weights stored in S3

### Q4 – Asset Similarity Search
- TF-IDF text embeddings + cosine similarity (text assets & templates)
- Dense vector cosine (visual assets, CLIP in prod)
- Hybrid search: weighted fusion of text + visual scores
- Filtering by asset_type

### Q5 – Fallback System
- Circuit breaker: CLOSED → OPEN → HALF-OPEN state machine
- Async timeout handling with asyncio.wait_for
- Graceful degradation: retry queue + user-friendly messaging
- Per-provider failure tracking

### Q6 – High-Volume Architecture (design)
- Async Redis/BullMQ job queue
- Response caching (hash prompt → CDN URL)
- Horizontal worker autoscaling (K8s HPA on queue depth)
- Rate limiting per user tier
- Cost routing: cheap providers for low-priority jobs

## Production upgrade path

| Current (demo) | Production swap |
|---|---|
| TF-IDF vectors | sentence-transformers + pgvector HNSW |
| Random visual embeddings | CLIP ViT-B/32 |
| asyncio.sleep simulated providers | Real provider SDKs |
| In-memory job store | Redis |
| In-memory circuit breaker | Redis-backed (shared across workers) |
