---
title: "Design a Rate Limiter"
date: 2026-12-27
summary: "End-to-end design of a distributed rate limiter: requirements, sizing math, placement, the five classic algorithms, atomic Redis Lua token bucket, rules, 429 headers, race conditions, synchronization, local quota leasing, hot keys, fail-open vs fail-closed, multi-DC sync, shadow rollout, and monitoring."
tags: [System Design, Rate Limiting, Distributed Systems, Redis, API Gateway]
---

A rate limiter caps how many requests (or how much cost) a client can send within a time window. It protects services against three things:

- **Resource starvation and DoS**: stops abusive traffic and bots from exhausting capacity.
- **Cost control**: limits wasted calls to paid downstream APIs (payments, SMS, credit checks, LLM tokens).
- **Server stability**: shields backends from traffic spikes and misbehaving clients.

---

## Requirements and scope

### Design assumptions

- **Server-side only**: client-side limits are easily bypassed or forged.
- **Flexible keys**: throttle by IP, user ID, API key, tenant, endpoint, or custom attributes.
- **Distributed**: runs across many servers and multiple regions.
- **Placement**: standalone API gateway or shared middleware rather than duplicated in every service.
- **Clear feedback**: rejected callers receive `429 Too Many Requests` with backoff headers.

### Functional and non-functional requirements

- **Accurate enforcement**: enforce configurable limits per rule without letting abusive bursts slip past.
- **Low latency**: overhead on the request path should stay sub-millisecond (or low single-digit ms max).
- **Minimal memory**: store compact per-key state with automatic expiration for idle keys.
- **Distributed consistency**: multiple nodes share a coherent view of client usage.
- **High fault tolerance**: a cache outage or timeout must not bring down the entire API.

### Back-of-the-envelope sizing

Assume **100M active keys (users/IPs)** and **1M peak QPS** globally:

- **Memory (token bucket)**: ~100 bytes/key (key + `tokens` + `last_refill` + Redis metadata).
  `100M × 100 B ≈ 10 GB` (budget ~25–30 GB total with replication and headroom).
- **Memory contrast (sliding window log)**: 100 timestamps/key × ~16–24 B (sorted-set overhead) ≈ **160–240 GB** — and grows unboundedly under heavy abuse if rejected requests are logged.
- **Throughput**: one Redis primary handles ~50k–100k simple/Lua ops/sec.
  `1M QPS / 50k–100k ≈ 10–20 primary shards` (+ replicas for failover).
- **Latency budget**: a single same-DC Redis hop takes ~0.3–1 ms. If every call cannot afford that hop, use local batching / quota leasing (covered in the deep dive).

---

## High-level design

### Where to put the rate limiter

```
   client ──▶ ┌──────────────────┐  allowed   ┌─────────────┐
              │   RATE LIMITER   │──────────▶ │ API SERVERS │
              │  (API gateway /  │            └─────────────┘
              │   middleware)    │
              └────────┬─────────┘
         over limit    │
   ◀── 429 Too Many Requests
```

- **API gateway (default)**: already terminates TLS and handles auth, routing, and IP filtering. Managed/commercial gateways save build effort when bandwidth is tight.
- **Custom middleware**: makes sense if you need full control over algorithms, weighted costs, or custom routing rules—keep it as a shared library/sidecar so microservices do not re-implement it inconsistently.

### Rate limiting algorithms

#### 1. Token bucket

A bucket holds up to `capacity` tokens. Tokens refill at `rate` per second, capped at `capacity`. Each request consumes **1 token** (or `cost` units for weighted limits). If there are enough tokens, forward the request; otherwise reject it.

```
          refill: r tokens/sec
                  │
                  ▼
            ┌───────────┐
            │ ● ● ● ●   │  bucket size = capacity (4)
            └─────┬─────┘
                  │ request arrives → takes 1 (or cost) token
        enough? ──┴─── yes ──▶ forward request
                   │
                   no ──▶ drop (429)
```

Two parameters control behavior:

- **Bucket size (`capacity`)**: maximum burst allowed.
- **Refill rate (`rate`)**: sustained throughput allowed.

Use separate buckets per rule (e.g. `POST /post`, `POST /login`, global tenant limit).

**Atomic Redis Lua script** (runs single-threaded on Redis, no read-modify-write race, handles variable `cost`, clock-skew-safe with `TIME`, auto-expires idle keys):

```lua
-- KEYS[1] = bucket key
-- ARGV    = {capacity, refill_rate_per_sec, cost}
local capacity = tonumber(ARGV[1])
local rate     = tonumber(ARGV[2])
local cost     = tonumber(ARGV[3])

local t   = redis.call("TIME")
local now = tonumber(t[1]) + tonumber(t[2]) / 1e6

local data   = redis.call("HMGET", KEYS[1], "tokens", "last")
local tokens = tonumber(data[1]) or capacity
local last   = tonumber(data[2]) or now

tokens = math.min(capacity, tokens + math.max(0, now - last) * rate)
local ttl = math.ceil(capacity / rate) + 1

if tokens < cost then
    redis.call("HSET", KEYS[1], "tokens", tokens, "last", now)
    redis.call("EXPIRE", KEYS[1], ttl)
    local retry_after = math.ceil((cost - tokens) / rate)
    return {0, math.floor(tokens), retry_after}
end

tokens = tokens - cost
redis.call("HSET", KEYS[1], "tokens", tokens, "last", now)
redis.call("EXPIRE", KEYS[1], ttl)
return {1, math.floor(tokens), 0}
```

- **Pros**: simple, memory-efficient, **allows controlled bursts**, naturally extends to weighted/cost-based limits.
- **Cons**: tuning bucket size and refill rate together requires traffic data.
- **Used by**: Amazon, Stripe (strong default choice).

#### 2. Leaking bucket

Requests enter a **FIFO queue**. If the queue is full, new requests are dropped. Requests drain out at a fixed rate.

```
   requests ──▶ ┌──────────────────┐  queue full? ──▶ drop (429)
                │ [r4][r3][r2][r1] │  FIFO queue (bucket size)
                └────────┬─────────┘
                         │ fixed outflow rate
                         ▼
                    API servers
```

- **Pros**: bounded memory, **smooth and constant output rate**—ideal when downstream systems need a steady pace.
- **Cons**: bursts fill the queue with old requests and starve newer ones; hard to tune.
- **Used by**: Shopify, network traffic shaping.

#### 3. Fixed window counter

Divide time into fixed intervals (e.g. 1 minute) and keep one counter per window (`INCR` + `EXPIRE`). Drop requests once the count exceeds the limit until the window resets.

```
   limit = 5/min
   | 12:00:00    12:00:59 | 12:01:00    12:01:59 |
   |               ✓✓✓✓✓  | ✓✓✓✓✓                |
                   └──────┴──────┘
                   10 requests in 2s! (boundary burst)
```

- **Pros**: lowest memory, trivial to implement.
- **Cons**: **up to 2× burst at window boundaries**.

#### 4. Sliding window log

Store every request timestamp in a Redis sorted set (`ZSET`). On each request: drop scores `< now - window`, add the new timestamp, and allow only if `ZCARD ≤ limit`.

```
   limit = 2/min, window = 60s

   1:00:01  log: [1:00:01]                         size 1 ≤ 2 → allow
   1:00:30  log: [1:00:01, 1:00:30]                size 2 ≤ 2 → allow
   1:00:50  log: [1:00:01, 1:00:30, 1:00:50]       size 3 > 2 → drop
   1:01:40  remove < 1:00:40 → [1:00:50, 1:01:40]  size 2 ≤ 2 → allow
```

- **Pros**: **exact**—never exceeds the limit in any rolling window.
- **Cons**: **high memory**, because every timestamp is stored (including rejected requests).

#### 5. Sliding window counter

Hybrid of fixed window counter and sliding window log. Keep counts for the previous and current fixed windows and weight the previous window by its overlap with the rolling window:

```
   count = current_window_count + previous_window_count × overlap_percentage
```

Example: `limit = 7/min`, request arrives **30% into** the current minute (**70%** overlap with the previous minute):

```
   |  previous min: 5  |  current min: 3  |
                       ◄──── 30% ────►
           └─────────── 1 min rolling ───────────┘
                   70% overlap        30%

   estimate = 3 + 5 × 0.70 = 6.5  <  7  →  allow
```

- **Pros**: smooths boundary spikes with only **2 counters per key**.
- **Cons**: approximate (assumes even distribution across the previous window); in practice very close (Cloudflare measured ~0.003% misclassification).
- **Used by**: Cloudflare.

#### Comparison

| Algorithm | Bursts | Memory | Accuracy | Best for |
| --- | --- | --- | --- | --- |
| **Token bucket** | Allowed (up to size) | Low | Good | General APIs, weighted cost (default) |
| **Leaking bucket** | Smoothed out | Low (queue) | Good | Steady downstream traffic |
| **Fixed window counter** | Up to 2× at edge | Lowest | Weak at edges | Simple quotas, rough caps |
| **Sliding window log** | Prevented | High | Exact | Low volume needing precision |
| **Sliding window counter** | Mostly smoothed | Low | Very close | High scale, accurate enough |

Also worth noting: **GCRA** (Generic Cell Rate Algorithm) implements a leaky/token bucket using a single timestamp per key (the theoretical arrival time), as used by `redis-cell`.

### High-level architecture

Do not put counters in a disk-backed relational DB—disk I/O kills request latency. Use an in-memory store like **Redis** (fast, atomic scripts, built-in TTL via `EXPIRE`).

```
   client ──▶ ┌──────────────────────────┐    allowed    ┌─────────────┐
              │  RATE LIMITER MIDDLEWARE │──────────────▶│ API SERVERS │
              └────────────┬─────────────┘               └─────────────┘
                           │ atomic check + update
                           ▼
                      ┌─────────┐
                      │  REDIS  │  in-memory, TTL (Lua / INCR + EXPIRE)
                      └─────────┘
```

---

## Deep dive

### Detailed architecture

```
                              ┌───────────────┐
                              │ Rules on disk │
                              └───────┬───────┘
                                      │ pull periodically
                                      ▼
                                ┌───────────┐
                                │  Workers  │
                                └─────┬─────┘
                                      │ sync
                                      ▼
   ┌────────┐    HTTP      ┌──────────────────────┐    allowed    ┌─────────────┐
   │ Client │─────────────▶│     Rate limiter     │──────────────▶│ API Servers │
   └────────┘              │      middleware      │               └─────────────┘
        ▲                  │    ┌─────────────┐   │
        │                  │    │ Rules cache │   │
        │                  │    └─────────────┘   │
        │                  └───┬──────────────┬───┘
        │  429 + headers       │              │ atomic check / update
        │  (if dropped)        ▼              ▼
        └────────── [drop OR enqueue]    ┌─────────┐
                           │             │  Redis  │
                           ▼             └─────────┘
                    ┌──────────────┐
                    │Message Queue │  (process later if needed)
                    └──────────────┘
```

### Rules and hierarchical evaluation

Rules are stored as config (YAML/JSON) on disk or in a DB and periodically pulled into each node's **in-memory rules cache** so lookups never hit disk:

```yaml
domain: messaging
descriptors:
  - key: message_type
    value: marketing
    rate_limit:
      unit: day
      requests_per_unit: 5

domain: auth
descriptors:
  - key: auth_type
    value: login
    rate_limit:
      unit: minute
      requests_per_unit: 5
```

When multiple rules apply (**global → per-tenant → per-user → per-endpoint**), evaluate them in order and **short-circuit on the first rejection** (broadest/cheapest first to protect Redis from wasted work).

### Weighted / cost-based limiting

Not all requests cost 1 unit. For expensive search queries, batch endpoints, or LLM APIs, deduct a request **cost** (e.g. estimated input+output tokens) instead of `1`. Token bucket supports this directly with the `cost` argument in the Lua script above.

### Response handling and headers

On limit exceeded, return **HTTP `429 Too Many Requests`**. Depending on the workload, either **drop** immediately (most APIs) or **enqueue** into a message queue for deferred processing (e.g. bursty writes you must not lose).

| Header | Meaning |
| --- | --- |
| `X-Ratelimit-Remaining` | Remaining requests/units in the current window |
| `X-Ratelimit-Limit` | Total allowed requests/units per window |
| `X-Ratelimit-Retry-After` | Seconds to wait before retrying (returned on `429`) |

### Distributed environment challenges

#### 1. Race conditions

Two concurrent requests can read the same counter before either writes back:

```
   Redis counter = 3 (limit = 5)

   Request A: reads 3 ──────────┐      writes 4 (3 + 1)
   Request B:      reads 3 ─────┴───── writes 4 (3 + 1)

   Expected: 5   Actual: 4  (1 request slipped by)
```

- **Avoid locks**: lock contention crushes throughput on hot paths.
- **Use Redis Lua scripts** (preferred): entire read → refill/check → write runs atomically.
- **Use Redis sorted sets** with atomic commands/pipelines for sliding window log.

#### 2. Synchronization across nodes

```
   PROBLEM: isolated local state           FIX: centralized Redis cluster

   Client 1 ─┐   ┌───────────┐             Client 1 ─┐   ┌───────────┐
             ├──▶│ Limiter 1 │ (own state)           ├──▶│ Limiter 1 │──┐
             │   └───────────┘                       │   └───────────┘  │   ┌───────┐
   Client 2 ─┤   ┌───────────┐             Client 2 ─┤   ┌───────────┐  ├──▶│ Redis │
             └──▶│ Limiter 2 │ (own state)           └──▶│ Limiter 2 │──┘   └───────┘
                 └───────────┘                           └───────────┘
```

- **Avoid sticky sessions**: pinning a user to one limiter node scales poorly and breaks on node failure or restart.
- **Centralize state in a Redis cluster** (sharded by rate-limit key) so every stateless limiter node sees the same global state.

#### 3. Avoiding a remote hop on every request

At very high QPS, a synchronous Redis call per request adds tail latency and creates a central bottleneck. Two standard optimizations trade tiny overshoot for sub-ms checks:

- **Local counters + async batch sync**: increment in local memory and flush deltas to Redis every few hundred ms (e.g. 100–500 ms).
- **Quota / token leasing**: each limiter node leases a small batch of tokens (say 50) from Redis in one call and serves locally until the batch runs low.

#### 4. Hot keys and NAT IPs

- **Hot key / celebrity shard**: a single viral API key can saturate one Redis shard. Mitigate with local fast-reject caching once a key is confirmed throttled (cache "blocked until T" briefly in memory), or split ultra-hot counters across sub-keys and aggregate asynchronously.
- **Shared NAT IPs**: corporate offices and mobile carriers share one IP across thousands of users. Prefer **user ID or API key** once authenticated; use IP-based limits mainly for unauthenticated traffic.

### Failure handling: fail-open vs fail-closed

Put a tight timeout (e.g. **2–5 ms**) on Redis calls so a slow cache never stalls API servers. Decide behavior per endpoint criticality:

| Endpoint type | On Redis error / timeout | Why |
| --- | --- | --- |
| General read/write APIs | **Fail-open** (allow + alert) | Protect availability; brief unthrottled traffic beats a full outage |
| Auth, billing, abuse-critical | **Fail-closed** or **conservative local fallback** | Prevent brute-force attacks or runaway cost |

### Multi-data-center and consistency

Cross-region RTT (~100 ms) is too expensive on the request path. Deploy rate limiters and Redis clusters at **edge data centers** close to users and sync counters asynchronously (**eventual consistency**). Slight temporary overshoot during global sync beats adding 100 ms to every request.

### Safe rollout and monitoring

- **Shadow (dry-run) mode**: deploy new rules logging *"would have returned 429"* before enforcing, to inspect false positives and tune thresholds safely.
- **Key metrics**:
  - `429` rate segmented by rule, endpoint, and tenant
  - Limiter p99 added latency
  - Redis error/timeout rate and failover/fallback activations
  - Algorithm effectiveness (e.g. unexpected mass drops during flash sales → tune burst size or switch algorithm)

---

## Additional considerations

- **Hard vs soft limits**: *hard* limits never exceed the threshold; *soft* limits tolerate small brief overshoots.
- **Multiple OSI layers**: this design operates at **L7 (HTTP)**; pair it with **L3 (IP)** filtering (e.g. `iptables` / edge firewall) to absorb volumetric floods early.
- **Client-side best practices**: cache responses locally, respect published quotas, catch `429` gracefully without crashing, and retry with exponential backoff using `Retry-After`.

---

## Quick revision checklist

- **Sizing**: 100M keys × ~100 B ≈ 10 GB Redis (vs 160 GB+ for sliding window log); 10–20 primary shards for 1M QPS.
- **Placement**: server-side API gateway / middleware; never trust client-side limits.
- **Algorithm**: token bucket (bursts + weighted `cost`); sliding window counter for tight rolling accuracy on low memory.
- **Atomicity**: Redis Lua script with `TIME`, `HSET`, and `EXPIRE` (no locks, no race conditions, no memory leaks).
- **Scale & hot paths**: centralized Redis cluster (no sticky sessions); add local batch sync / quota leasing + local blocked-key cache for hot keys.
- **Failure**: 2–5 ms timeout; fail-open for general APIs, fail-closed or local fallback for auth/billing.
- **Identity**: prefer user ID / API key over raw IP to avoid NAT collateral damage.
- **Multi-DC & rollout**: edge clusters with eventual consistency; launch rules in shadow mode first; monitor `429`s, p99 latency, and fallbacks.
