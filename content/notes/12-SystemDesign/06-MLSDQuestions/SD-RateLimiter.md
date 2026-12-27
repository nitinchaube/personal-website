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
- **Memory contrast (sliding window log)**: 100 timestamps/key × ~16–24 B (sorted-set overhead) ≈ **160–240 GB**, and grows unboundedly under heavy abuse if rejected requests are logged.
- **Throughput**: one Redis primary handles ~50k–100k simple/Lua ops/sec.
  `1M QPS / 50k–100k ≈ 10–20 primary shards` (+ replicas for failover).
- **Latency budget**: a single same-DC Redis hop takes ~0.3–1 ms. If every call cannot afford that hop, use local batching / quota leasing (covered in the deep dive).

---

## High-level design

### Where to put the rate limiter

![Distributed rate limiter architecture: async rule loading above, stateless API gateway and Redis cluster on the hot path, 429 headers back to the client or optional message queue](assets/SD-RateLimiter/architecture.svg)

- **API gateway (default)**: already terminates TLS and handles auth, routing, and IP filtering. Managed/commercial gateways save build effort when bandwidth is tight.
- **Custom middleware**: makes sense if you need full control over algorithms, weighted costs, or custom routing rules. Keep it as a shared library/sidecar so microservices do not re-implement it inconsistently.

### Rate limiting algorithms

![Comparison of the five rate limiting algorithms: token bucket, leaking bucket, fixed window counter, sliding window log, and sliding window counter](assets/SD-RateLimiter/algorithms.svg)

#### 1. Token bucket

A bucket holds up to `capacity` tokens. Tokens refill at `rate` per second, capped at `capacity`. Each request consumes **1 token** (or `cost` units for weighted limits). If there are enough tokens, forward the request; otherwise reject it.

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

- **Pros**: bounded memory, **smooth and constant output rate**. Ideal when downstream systems need a steady pace.
- **Cons**: bursts fill the queue with old requests and starve newer ones; hard to tune.
- **Used by**: Shopify, network traffic shaping.

#### 3. Fixed window counter

Divide time into fixed intervals (e.g. 1 minute) and keep one counter per window (`INCR` + `EXPIRE`). Drop requests once the count exceeds the limit until the window resets. With a limit of 5/min, 5 requests at `12:00:59` and 5 more at `12:01:00` let **10 requests through in 2 seconds**.

- **Pros**: lowest memory, trivial to implement.
- **Cons**: **up to 2× burst at window boundaries**.

#### 4. Sliding window log

Store every request timestamp in a Redis sorted set (`ZSET`). On each request: drop scores `< now - window`, add the new timestamp, and allow only if `ZCARD ≤ limit`.

- **Pros**: **exact**. Never exceeds the limit in any rolling window.
- **Cons**: **high memory**, because every timestamp is stored (including rejected requests).

#### 5. Sliding window counter

Hybrid of fixed window counter and sliding window log. Keep counts for the previous and current fixed windows and weight the previous window by its overlap with the rolling window:

```
count = current_window_count + previous_window_count × overlap_percentage
```

With `limit = 7/min`, if a request arrives 30% into the current minute (70% overlap with the previous minute containing 5 requests, and 3 in the current): `3 + 5 × 0.70 = 6.5 < 7`, so allow.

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

### Storage choice

Do not put counters in a disk-backed relational DB: disk I/O kills request latency. Use an in-memory store like **Redis** (fast, atomic Lua scripts, built-in TTL via `EXPIRE`), as shown in the architecture diagram above.

---

## Deep dive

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

![Two distributed traps: race conditions on read-modify-write fixed by atomic Redis Lua scripts, and split node state fixed by stateless limiters sharing a centralized Redis cluster](assets/SD-RateLimiter/distributed.svg)

#### 1. Race conditions

Two concurrent requests can read the same counter before either writes back, silently losing an increment:

- **Avoid locks**: lock contention crushes throughput on hot paths.
- **Use Redis Lua scripts** (preferred): entire read → refill/check → write runs atomically.
- **Use Redis sorted sets** with atomic commands/pipelines for sliding window log.

#### 2. Synchronization across nodes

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

---

## Frequently asked questions

**1. Why can you not rely on client-side rate limiting?**
Clients are untrusted. Attackers, scripts, and misbehaving SDKs can bypass or modify client-side code trivially. Client-side throttling is still helpful for good UX and saving wasted network calls, but enforcement must always happen server-side.

**2. Should the rate limiter live in the API gateway, a sidecar, or inside application code?**
Prefer the API gateway (or a sidecar proxy like Envoy) when you have one, because it rejects bad traffic before it consumes app CPU, keeps limits consistent across languages, and pairs naturally with auth and TLS termination. Put it inside app code only when the limit depends on deep domain logic or you have very few services and need zero extra hops.

**3. What is the difference between token bucket and leaking bucket?**
Token bucket refills tokens up to `capacity` and allows **short bursts** as long as tokens are available, making it ideal for general APIs. Leaking bucket puts requests into a FIFO queue and drains them at a **fixed constant rate**, smoothing bursts out to protect fragile downstream systems, though queued old requests can starve newer ones.

**4. What is the boundary burst problem in fixed window counter, and how do you fix it?**
If the limit is 5 req/min, a client can send 5 requests at `12:00:59` and 5 more at `12:01:00`, slipping **10 requests through in 2 seconds** (2× the intended limit). Fix it by switching to **sliding window counter** (weights the previous window by overlap), **token bucket** (continuous refill), or **sliding window log** (exact timestamps).

**5. Why does sliding window log use so much memory, and how does sliding window counter beat it?**
Sliding window log stores the exact timestamp of every request in a Redis sorted set (`ZSET`), including rejected ones, so memory blows up under heavy abuse (often 10× to 20× more than token bucket). Sliding window counter keeps only **2 integers per key** (previous and current window counts) and approximates the rolling total using overlap weighting, staying within ~0.003% error in practice.

**6. How do you pick among the five algorithms quickly?**
Default to **token bucket** for most APIs (burst-friendly, low memory, supports weighted `cost`). Use **leaking bucket** when downstream needs a strict steady outflow, **sliding window counter** for tight rolling window quotas at low memory, **sliding window log** only for low-volume endpoints needing exact precision, and **fixed window** only for rough, simple quotas.

**7. What is GCRA, and why do production gateways like it?**
GCRA (Generic Cell Rate Algorithm) behaves like a leaky/token bucket but stores only **one value per key**: the theoretical arrival time (`TAT`). It uses less memory than storing both `tokens` and `last_refill`, maps cleanly to a single key in Redis (used by `redis-cell`), and is mathematically exact without needing background timers.

**8. Two requests for the same user arrive at the exact same millisecond with only 1 token left. What happens?**
A naive `GET -> compute -> SET` lets both read `tokens = 1`, subtract 1, and pass, violating the limit (a read-modify-write race condition). Fix it by executing refill, check, decrement, and `EXPIRE` inside a single **Redis Lua script**, which runs atomically on Redis's single thread so only one request gets the token and the other gets `429`.

**9. Why not use distributed locks instead of Redis Lua scripts?**
Locks add extra network round-trips, serialize unrelated traffic, hurt tail latency under contention, and require careful lease/TTL handling if a lock holder crashes. A Lua script runs atomically in microseconds directly inside Redis with no lock coordination overhead.

**10. What happens if two rate limiter servers have skewed system clocks?**
If you pass `now` from each app server's clock, a node that is 2 seconds behind can miscalculate refills or grant free tokens. Fix it by calling **`redis.call("TIME")`** inside the Lua script so all checks share one authoritative clock, and still guard elapsed time with `math.max(0, now - last)`.

**11. Why use Redis instead of a relational database like Postgres or MySQL?**
Every API request hits the rate limiter, so disk I/O and transactional row locking on an RDBMS quickly become the bottleneck and add tens of milliseconds of latency. Redis keeps counters in RAM for sub-millisecond ops, executes Lua atomically, and supports automatic key cleanup via `EXPIRE`.

**12. How do you stop inactive users from leaking memory in Redis forever?**
Always attach a TTL when updating a key: for token bucket, `EXPIRE key (ceil(capacity / rate) + 1)` seconds guarantees the key only lives until the bucket would have fully refilled anyway. Pair this with an eviction policy (e.g. `allkeys-lru`) as a safety net so Redis never OOMs during an IP-spoofing attack.

**13. Redis goes down or times out. Do you fail-open or fail-closed?**
Put a tight timeout (2 to 5 ms) on Redis calls first. For **general public APIs**, **fail-open** (allow traffic and alert) so a limiter outage does not take down the entire product. For **auth/login, billing, or paid third-party APIs**, **fail-closed** (or fall back to a conservative local in-memory limiter) to prevent brute-force attacks or runaway cost.

**14. At 1M+ QPS, a remote Redis hop per request adds latency and load. How do you optimize it?**
Keep hot state closer to the caller with one of two patterns: (1) **local counters + async batch sync**, updating in-memory counts on each gateway node and flushing deltas to Redis every 100 to 500 ms; or (2) **quota/token leasing**, where each node leases a batch of tokens (e.g. 50) in a single Redis call and serves locally until exhausted. Both trade a small bounded overshoot for sub-millisecond checks.

**15. With many rate limiter servers behind a load balancer, why avoid sticky sessions?**
Sticky sessions route one user to one node so local state stays consistent, but they break on node crashes or autoscaling events and create uneven load distribution when heavy users cluster on one box. Keep limiter nodes **stateless** and share counters through a centralized **Redis cluster** sharded by rate-limit key.

**16. A single viral API key or bot hammers one Redis shard (hot key problem). How do you handle it?**
First, cache confirmed **blocked keys locally** in gateway memory ("reject until T") so abusive traffic stops hitting Redis altogether. Second, for legitimately massive keys that must keep counting accurately, split the counter into `N` sub-keys (`key:0`..`key:N-1`) spread across shards and aggregate periodically, or enforce a coarse edge limit upstream.

**17. How do you enforce a global limit (e.g. 100 req/min) across US, EU, and Asia data centers?**
Synchronizing a counter synchronously across continents adds 100+ ms to every request, which is unacceptable. Either **split the quota across regions** (static or dynamically rebalanced based on traffic, e.g. US 60 / EU 40) or keep **local regional Redis clusters** and sync asynchronously with eventual consistency, accepting minor overshoot if a user hops regions rapidly.

**18. Rate limiting by IP breaks an entire office or mobile carrier behind NAT. How do you avoid that?**
Prefer **authenticated identity** (`user_id`, `api_key`, or `tenant_id`) whenever a request carries a valid token. Use IP-based limiting mainly for unauthenticated endpoints (login, signup, public search), with more generous bursts or layered signals (IP + endpoint + device/TLS fingerprint) to limit collateral damage.

**19. How do you support different tiers (Free, Pro, internal) and expensive endpoints like LLM APIs?**
Extract the caller's tier from the auth/JWT layer before the limiter runs, then match against composite keys (`rate:{tenant}:{tier}:{user}:{endpoint}`) using rules cached in gateway memory and refreshed from a config store (DB, etcd, or pub/sub). Evaluate cheapest/broadest rules first (global → tenant → user → endpoint) and pass a variable **`cost`** (such as estimated tokens or query weight) into the token bucket Lua script instead of always deducting `1`.

**20. How do you roll out new rules safely, and what should a `429` response look like?**
Ship new rules in **shadow (dry-run) mode** first, logging *"would have returned 429"* to verify false positives before enforcing, and monitor `429` rates by rule, p99 limiter latency, and Redis errors. When enforcing, return `429 Too Many Requests` with `X-Ratelimit-Limit`, `X-Ratelimit-Remaining`, `X-Ratelimit-Reset` (or `Retry-After` seconds), and have clients retry using **exponential backoff with jitter** to avoid synchronized retry storms.

