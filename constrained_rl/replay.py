"""Bounded recent replay and an older, information-ranked archive."""

from collections import Counter
import heapq
from math import sqrt
from typing import NamedTuple
import zlib

import numpy as np


class Experience(NamedTuple):
    state: bytes
    action: object
    target: float
    episode: int
    floor: int
    outcome: str
    bucket: object

    def observation(self):
        return np.frombuffer(zlib.decompress(self.state), dtype='<f2')


def pack(state, action, target, episode, floor, outcome, bucket):
    blob = np.asarray(state, dtype='<f2').tobytes()
    return Experience(zlib.compress(blob, level=1), action, target, episode, floor, outcome, bucket)


def bucket(state, decision_floor):
    # Existing observation fields contain log-scaled current and maximum HP, and the type one-hot.
    hp, maximum = np.expm1(state[:2].astype(np.float32))
    health = max(0, min(3, int(4 * hp / max(maximum, 1e-6))))
    return decision_floor // 10, health, int(np.argmax(state[11:15]))


class Replay:
    def __init__(self, capacity):
        if capacity < 4 or capacity % 4:
            raise ValueError('Replay capacity must be a positive multiple of four')
        self.capacity = capacity
        self.recent = []
        self.information = []
        self.pending = []
        self.cursor = 0
        self.serial = 0
        self.actions = Counter()
        self.buckets = Counter()

    def __len__(self):
        return len(self.recent) + len(self.information)

    def add(self, item):
        if len(self.recent) < self.capacity * 3 // 4:
            self.recent.append(item)
        else:
            evicted = self.recent[self.cursor]
            self.pending.append(evicted)
            for counts, key in ((self.actions, evicted.action), (self.buckets, evicted.bucket)):
                counts[key] -= 1
                if not counts[key]:
                    del counts[key]
            self.recent[self.cursor] = item
            self.cursor = (self.cursor + 1) % len(self.recent)
        self.actions[item.action] += 1
        self.buckets[item.bucket] += 1

    def archive_evicted(self, predict):
        limit = self.capacity // 4
        for begin in range(0, len(self.pending), 512):
            items = self.pending[begin:begin + 512]
            for item, estimate in zip(items, predict(items), strict=True):
                error = abs(float(estimate) - item.target)
                priority = (min(error, 30) / 10 + item.floor / 100
                            + 1 / sqrt(1 + self.actions[item.action])
                            + 1 / sqrt(1 + self.buckets[item.bucket]))
                self.serial += 1
                entry = priority, self.serial, item
                if len(self.information) < limit:
                    heapq.heappush(self.information, entry)
                elif entry[:2] > self.information[0][:2]:
                    heapq.heapreplace(self.information, entry)
        self.pending.clear()

    def partitions(self):
        return ('recent', self.recent, 1.), ('high_information', [row[2] for row in self.information], .5)

    def batches(self, rng, batch, updates):
        (_, recent, recent_weight), (_, archive, archive_weight) = self.partitions()
        archived = min(batch // 4, len(archive))
        recent_count = min(batch - archived, len(recent))
        archived = min(batch - recent_count, len(archive))

        def draws(pool, count):
            indices = []
            for _ in range(updates):
                if len(indices) < count:
                    indices = list(range(len(pool)))
                    rng.shuffle(indices)
                start = len(indices) - count
                yield [pool[i] for i in indices[start:]]
                del indices[start:]

        for new, old in zip(draws(recent, recent_count), draws(archive, archived)):
            yield [(item, recent_weight) for item in new] + [(item, archive_weight) for item in old]

    def diagnostics(self, predict, rng, span, *, include_actions=True):
        result = {}
        for name, records, _ in self.partitions():
            outcomes = Counter(row.outcome for row in records)
            progress = Counter('gained_5_or_more' if row.target >= 5 else 'gained_under_5' for row in records)
            timing = Counter(str((row.episode - 1) // span * span + span) for row in records)
            actions = Counter(str(row.action) for row in records) if include_actions else {}
            sample = rng.sample(records, min(256, len(records)))
            errors = Counter(str(int(abs(float(q) - row.target))) for row, q in zip(sample, predict(sample), strict=True)) if sample else {}
            result[name] = dict(count=len(records), capacity=self.capacity * (3 if name=='recent' else 1) // 4,
                                outcomes=dict(outcomes), progress=dict(progress), episode_blocks=dict(timing),
                                actions=dict(actions), absolute_error_sample=dict(errors),
                                compressed_bytes=sum(len(row.state) for row in records))
        return result
