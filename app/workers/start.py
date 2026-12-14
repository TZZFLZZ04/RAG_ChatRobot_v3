"""Compose entry point. Release images must not silently resume earlier model jobs."""
from __future__ import annotations

import os

from redis import Redis

from app.core.config import get_settings
from app.rag.run_identity import worker_commit


def require_idle_broker(broker: Redis, queue: str) -> None:
    """A Redis list alone misses deliveries that Kombu can restore on consumer startup."""
    from kombu.transport.redis import Channel

    unacked = broker.hlen(Channel.unacked_key)
    indexed = broker.zcard(Channel.unacked_index_key)
    keys = [queue.encode(), *((queue + Channel.sep + str(p)).encode()
                              for p in Channel.priority_steps if p)]
    ready = sum(broker.llen(key) for key in keys)
    if unacked or indexed or ready:
        raise ValueError(
            f"Release broker has pending messages: ready={ready}, unacked={unacked}, indexed={indexed}. "
            "Keep workers stopped and select an isolated broker. Do not purge existing jobs."
        )


def check_broker() -> None:
    settings = get_settings()
    broker = Redis.from_url(settings.effective_celery_broker_url, socket_timeout=5)
    require_idle_broker(broker, settings.celery_ingestion_queue)
    print("No pending or restorable messages in the release broker.", flush=True)


def main() -> None:
    # Standard ingestion workers may have legitimate queued documents at startup.
    if worker_commit():
        check_broker()
    os.execvp("celery", [
        "celery", "-A", "app.workers.celery_app.celery_app", "worker", "--loglevel=INFO", "--pool=solo",
    ])


if __name__ == "__main__":
    main()
