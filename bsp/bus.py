"""Message-bus abstraction: Kafka in real runs, in-memory for tests/dry-runs/laptop-without-docker.

Interface is deliberately tiny so every service is bus-agnostic:
    bus.publish(topic, key, value_bytes)
    bus.subscribe(topics, group) -> iterator of (topic, key, value_bytes)
"""
from __future__ import annotations
import queue
import threading
import time
from collections import defaultdict
from typing import Iterator, Optional, Protocol, Sequence, Tuple

Message = Tuple[str, Optional[str], bytes]


class Bus(Protocol):
    def publish(self, topic: str, key: Optional[str], value: bytes) -> None: ...
    def subscribe(self, topics: Sequence[str], group: str, timeout_s: float = 1.0,
                  idle_stop_s: Optional[float] = None) -> Iterator[Message]: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class MemoryBus:
    """Fan-out by consumer group, like Kafka: each group gets every message once.

    Messages carry a global sequence number so a consumer subscribed to several topics sees them in
    publish (= arrival) order, as a live stream would, instead of draining topics round-robin."""

    def __init__(self):
        self._lock = threading.Lock()
        self._queues: dict[tuple[str, str], queue.Queue] = {}
        self._groups: dict[str, list[str]] = defaultdict(list)  # topic -> groups
        self._backlog: dict[str, list[tuple[int, Message]]] = defaultdict(list)  # replay for late subscribers
        self._seq = 0

    def publish(self, topic, key, value):
        msg = (topic, key, value)
        with self._lock:
            self._seq += 1
            item = (self._seq, msg)
            self._backlog[topic].append(item)
            for g in self._groups[topic]:
                self._queues[(topic, g)].put(item)

    def subscribe(self, topics, group, timeout_s=1.0, idle_stop_s=None):
        mine: list[queue.Queue] = []
        with self._lock:
            for t in topics:
                k = (t, group)
                if k not in self._queues:
                    q: queue.Queue = queue.Queue()
                    for m in self._backlog[t]:  # like auto.offset.reset=earliest
                        q.put(m)
                    self._queues[k] = q
                    self._groups[t].append(group)
                mine.append(self._queues[k])
        heads: list = [None] * len(mine)
        while True:
            for i, q in enumerate(mine):
                if heads[i] is None:
                    try:
                        heads[i] = q.get_nowait()
                    except queue.Empty:
                        pass
            ready = [i for i, h in enumerate(heads) if h is not None]
            if ready:
                i = min(ready, key=lambda j: heads[j][0])   # earliest published first
                item, heads[i] = heads[i], None
                yield item[1]
                continue
            # idle: stop iteration so batch/dry-run consumers can terminate
            threading.Event().wait(min(timeout_s, 0.05))
            if all(q.empty() for q in mine):
                return

    def flush(self): ...
    def close(self): ...


class KafkaBus:
    def __init__(self, bootstrap: str):
        from confluent_kafka import Producer
        self._bootstrap = bootstrap
        self._producer = Producer({
            "bootstrap.servers": bootstrap,
            "linger.ms": 5,          # small batching, still low latency
            "compression.type": "lz4",
            "enable.idempotence": True,
        })

    def publish(self, topic, key, value):
        self._producer.produce(topic, value=value, key=key.encode() if key else None)
        self._producer.poll(0)

    def subscribe(self, topics, group, timeout_s=1.0, idle_stop_s=None):
        from confluent_kafka import Consumer
        c = Consumer({
            "bootstrap.servers": self._bootstrap,
            "group.id": group,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
        })
        c.subscribe(list(topics))
        last = time.monotonic()
        try:
            while True:
                m = c.poll(timeout_s)
                if m is None:
                    if idle_stop_s is not None and time.monotonic() - last > idle_stop_s:
                        return
                    continue
                last = time.monotonic()
                if m.error():
                    continue
                yield (m.topic(), m.key().decode() if m.key() else None, m.value())
        finally:
            c.close()

    def flush(self):
        self._producer.flush(10)

    def close(self):
        self.flush()


def ensure_topics(bootstrap: str, topics: Sequence[str], partitions: int = 1) -> None:
    from confluent_kafka.admin import AdminClient, NewTopic
    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=10).topics)
    new = [NewTopic(t, num_partitions=partitions, replication_factor=1) for t in topics if t not in existing]
    if new:
        for f in admin.create_topics(new).values():
            f.result()
