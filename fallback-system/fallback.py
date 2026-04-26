"""
KeaBuilder – AI Fallback & Circuit Breaker System
Handles provider failures, timeouts, and degraded service gracefully.
"""

import asyncio
import time
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, Any


class CircuitState(str, Enum):
    CLOSED   = "closed"    # Normal — requests pass through
    OPEN     = "open"      # Failing — requests blocked, fallback used
    HALF_OPEN = "half_open" # Testing — one probe allowed


@dataclass
class CircuitBreaker:
    name: str
    failure_threshold: int   = 3     # failures before opening
    recovery_timeout:  float = 30.0  # seconds before half-open
    success_threshold: int   = 2     # successes in half-open to close

    _state:          CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count:  int          = field(default=0, init=False)
    _success_count:  int          = field(default=0, init=False)
    _last_failure:   float        = field(default=0.0, init=False)

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.OPEN:
            if time.time() - self._last_failure >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._success_count = 0
        return self._state

    def record_success(self):
        if self.state == CircuitState.HALF_OPEN:
            self._success_count += 1
            if self._success_count >= self.success_threshold:
                self._state = CircuitState.CLOSED
                self._failure_count = 0
                print(f"  [circuit:{self.name}] CLOSED — service recovered")
        else:
            self._failure_count = max(0, self._failure_count - 1)

    def record_failure(self):
        self._failure_count += 1
        self._last_failure = time.time()
        if self._failure_count >= self.failure_threshold:
            self._state = CircuitState.OPEN
            print(f"  [circuit:{self.name}] OPEN — too many failures, blocking requests")

    def can_attempt(self) -> bool:
        s = self.state
        if s == CircuitState.CLOSED:
            return True
        if s == CircuitState.HALF_OPEN:
            return True  # Allow one probe
        return False  # OPEN — block


# ── Provider chains ──────────────────────────────────────────────────────────

@dataclass
class Provider:
    name: str
    call: Callable
    timeout: float = 10.0
    circuit: CircuitBreaker = field(init=False)

    def __post_init__(self):
        self.circuit = CircuitBreaker(name=self.name)


async def with_timeout_and_circuit(provider: Provider, *args, **kwargs) -> Any:
    if not provider.circuit.can_attempt():
        raise RuntimeError(f"Circuit OPEN for {provider.name}")
    try:
        result = await asyncio.wait_for(
            provider.call(*args, **kwargs),
            timeout=provider.timeout
        )
        provider.circuit.record_success()
        return result
    except Exception as e:
        provider.circuit.record_failure()
        raise


async def call_with_fallback(providers: list[Provider], *args, **kwargs) -> dict:
    """Try providers in order. Returns first success or degraded response."""
    errors = []
    for provider in providers:
        try:
            print(f"  Trying provider: {provider.name} [circuit={provider.circuit.state}]")
            result = await with_timeout_and_circuit(provider, *args, **kwargs)
            print(f"  Success: {provider.name}")
            return {"provider": provider.name, "result": result, "fallback_used": provider != providers[0]}
        except Exception as e:
            print(f"  Failed:  {provider.name} → {e}")
            errors.append({"provider": provider.name, "error": str(e)})

    # All providers failed → graceful degraded response
    return {
        "provider": None,
        "result": None,
        "fallback_used": True,
        "degraded": True,
        "errors": errors,
        "user_message": "We're experiencing high demand. Your request has been queued and will complete shortly."
    }


# ── Simulated providers ───────────────────────────────────────────────────────

async def primary_image_provider(prompt: str) -> str:
    """Simulates an unreliable primary provider."""
    await asyncio.sleep(0.1)
    if random.random() < 0.6:  # 60% failure rate for demo
        raise ConnectionError("stability-ai: 503 Service Unavailable")
    return f"https://cdn.keabuilder.io/img/primary_{hash(prompt) % 9999}.png"

async def secondary_image_provider(prompt: str) -> str:
    await asyncio.sleep(0.15)
    if random.random() < 0.2:  # 20% failure rate
        raise TimeoutError("dall-e-3: request timeout")
    return f"https://cdn.keabuilder.io/img/secondary_{hash(prompt) % 9999}.png"

async def tertiary_image_provider(prompt: str) -> str:
    """Cheap/fast backup — always available."""
    await asyncio.sleep(0.05)
    return f"https://cdn.keabuilder.io/img/fallback_{hash(prompt) % 9999}.png"


IMAGE_PROVIDERS = [
    Provider("stability-ai",  primary_image_provider,   timeout=8.0),
    Provider("openai-dall-e", secondary_image_provider, timeout=10.0),
    Provider("replicate",     tertiary_image_provider,  timeout=5.0),
]


# ── Queue-based retry for degraded cases ─────────────────────────────────────

RETRY_QUEUE = []

def enqueue_for_retry(job_id: str, prompt: str):
    RETRY_QUEUE.append({"job_id": job_id, "prompt": prompt, "enqueued_at": time.time()})
    print(f"  Queued job {job_id} for retry (queue depth: {len(RETRY_QUEUE)})")


# ── Demo ──────────────────────────────────────────────────────────────────────

async def demo():
    random.seed(42)
    prompts = [
        "Professional headshot, white background",
        "Funnel hero image, modern SaaS product",
        "Email campaign banner, minimalist design",
        "Social media post, bold typography",
        "Landing page illustration, abstract tech",
    ]

    print("── Fallback System Demo ─────────────────────────────────\n")
    for i, prompt in enumerate(prompts, 1):
        print(f"\nRequest {i}: {prompt[:45]}...")
        result = await call_with_fallback(IMAGE_PROVIDERS, prompt)

        if result.get("degraded"):
            enqueue_for_retry(f"job_{i:03d}", prompt)
            print(f"  → Degraded: {result['user_message']}")
        else:
            print(f"  → Output: {result['result']}")
            print(f"  → Fallback used: {result['fallback_used']}")

    print(f"\n── Circuit Breaker States ───────────────────────────────")
    for p in IMAGE_PROVIDERS:
        print(f"  {p.name:20} state={p.circuit.state:10} failures={p.circuit._failure_count}")

    print(f"\n── Retry Queue ({len(RETRY_QUEUE)} jobs) ─────────────────────────────")
    for item in RETRY_QUEUE:
        print(f"  job_id={item['job_id']}  prompt={item['prompt'][:40]}...")


if __name__ == "__main__":
    asyncio.run(demo())
