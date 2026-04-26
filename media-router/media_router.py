"""
KeaBuilder – Multi-Provider Media Router
Routes image / video / voice generation requests to the correct provider.
Includes async dispatch, output registry, and simulated provider calls.
"""

import asyncio
import uuid
import time
import json
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Optional


class MediaType(str, Enum):
    IMAGE = "image"
    VIDEO = "video"
    VOICE = "voice"


class JobStatus(str, Enum):
    QUEUED    = "queued"
    PROCESSING = "processing"
    COMPLETE  = "complete"
    FAILED    = "failed"


@dataclass
class MediaJob:
    job_id: str
    user_id: str
    media_type: MediaType
    prompt: str
    provider: str
    status: JobStatus
    output_url: Optional[str]
    metadata: dict
    created_at: float
    completed_at: Optional[float]


# ── Provider registry ────────────────────────────────────────────────────────
# Each provider declares: name, supported types, cost_per_unit, avg_latency_s

PROVIDERS = {
    MediaType.IMAGE: [
        {"name": "stability-ai",  "model": "stable-diffusion-xl", "cost": 0.002, "latency": 3},
        {"name": "openai-dall-e", "model": "dall-e-3",            "cost": 0.040, "latency": 5},
        {"name": "replicate",     "model": "sdxl-lightning",      "cost": 0.001, "latency": 2},
    ],
    MediaType.VIDEO: [
        {"name": "runway-ml",     "model": "gen-3-alpha",         "cost": 0.250, "latency": 30},
        {"name": "pika-labs",     "model": "pika-2.0",            "cost": 0.150, "latency": 20},
        {"name": "replicate",     "model": "animate-diff",        "cost": 0.050, "latency": 15},
    ],
    MediaType.VOICE: [
        {"name": "elevenlabs",    "model": "multilingual-v2",     "cost": 0.0003,"latency": 2},
        {"name": "openai-tts",    "model": "tts-1-hd",            "cost": 0.0001,"latency": 1},
        {"name": "playht",        "model": "play3.0-mini",        "cost": 0.0002,"latency": 2},
    ],
}

# In-memory job store (production: Redis or DB)
JOB_STORE: dict[str, MediaJob] = {}


# ── Routing logic ────────────────────────────────────────────────────────────

def select_provider(media_type: MediaType, quality: str = "standard") -> dict:
    """
    Route to provider based on media type + quality preference.
    quality = "fast" → lowest latency
    quality = "standard" → balanced cost/quality (index 0 = default)
    quality = "premium" → highest quality (most expensive)
    """
    options = PROVIDERS[media_type]
    if quality == "fast":
        return min(options, key=lambda p: p["latency"])
    elif quality == "premium":
        return max(options, key=lambda p: p["cost"])
    else:
        return options[0]  # curated default per media type


# ── Provider adapters (simulated — replace with real SDK calls) ──────────────

async def call_image_provider(provider: dict, prompt: str, params: dict) -> str:
    await asyncio.sleep(0.1)  # simulate network
    return f"https://cdn.keabuilder.io/outputs/img_{uuid.uuid4().hex[:8]}.png"

async def call_video_provider(provider: dict, prompt: str, params: dict) -> str:
    await asyncio.sleep(0.1)
    return f"https://cdn.keabuilder.io/outputs/vid_{uuid.uuid4().hex[:8]}.mp4"

async def call_voice_provider(provider: dict, prompt: str, params: dict) -> str:
    await asyncio.sleep(0.1)
    return f"https://cdn.keabuilder.io/outputs/aud_{uuid.uuid4().hex[:8]}.mp3"

PROVIDER_DISPATCH = {
    MediaType.IMAGE: call_image_provider,
    MediaType.VIDEO: call_video_provider,
    MediaType.VOICE: call_voice_provider,
}


# ── Job lifecycle ────────────────────────────────────────────────────────────

async def create_job(user_id: str, media_type: MediaType, prompt: str,
                     quality: str = "standard", extra_params: dict = None) -> MediaJob:
    provider = select_provider(media_type, quality)
    job = MediaJob(
        job_id=str(uuid.uuid4()),
        user_id=user_id,
        media_type=media_type,
        prompt=prompt,
        provider=provider["name"],
        status=JobStatus.QUEUED,
        output_url=None,
        metadata={"model": provider["model"], "quality": quality, "cost_usd": provider["cost"]},
        created_at=time.time(),
        completed_at=None
    )
    JOB_STORE[job.job_id] = job
    asyncio.create_task(process_job(job, provider, extra_params or {}))
    return job


async def process_job(job: MediaJob, provider: dict, params: dict):
    job.status = JobStatus.PROCESSING
    try:
        dispatch_fn = PROVIDER_DISPATCH[job.media_type]
        output_url  = await dispatch_fn(provider, job.prompt, params)
        job.output_url  = output_url
        job.status      = JobStatus.COMPLETE
        job.completed_at = time.time()
    except Exception as e:
        job.status = JobStatus.FAILED
        job.metadata["error"] = str(e)


def get_job(job_id: str) -> Optional[MediaJob]:
    return JOB_STORE.get(job_id)


# ── Demo ─────────────────────────────────────────────────────────────────────

async def demo():
    requests = [
        ("user_001", MediaType.IMAGE, "A professional headshot of a businesswoman, neutral background", "premium"),
        ("user_002", MediaType.VIDEO, "Product demo animation for a SaaS dashboard, clean and modern", "standard"),
        ("user_003", MediaType.VOICE, "Welcome to KeaBuilder! Let's build your first funnel together.", "fast"),
        ("user_001", MediaType.IMAGE, "Hero banner for a marketing funnel landing page, tech startup vibe", "fast"),
    ]

    jobs = []
    for user_id, media_type, prompt, quality in requests:
        job = await create_job(user_id, media_type, prompt, quality)
        jobs.append(job)
        print(f"Queued  [{job.media_type:5}] job_id={job.job_id[:8]}... → provider={job.provider}")

    await asyncio.sleep(0.5)  # let jobs process

    print("\n── Results ──────────────────────────────────────────────")
    for job in jobs:
        j = get_job(job.job_id)
        print(json.dumps({
            "job_id":     j.job_id[:8] + "...",
            "type":       j.media_type,
            "provider":   j.provider,
            "status":     j.status,
            "output_url": j.output_url,
            "cost_usd":   j.metadata["cost_usd"],
            "model":      j.metadata["model"],
        }, indent=2))


if __name__ == "__main__":
    asyncio.run(demo())
