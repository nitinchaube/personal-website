---
title: "System Design Fundamentals"
date: 2026-08-22
summary: "The standard building blocks: computer basics, design requirements and CAP, SQL vs NoSQL, vertical vs horizontal scaling, proxies, load balancers, replication, cache, CDN, stateless web tier, multiple data centers, message queues, sharding, back-of-the-envelope estimation, interview framework, networking, protocols, API types, design and security, and rate limiting."
tags: [System Design, Scalability, Databases, Caching, Sharding]
---

How a single-server app grows into one that serves millions, one component at a time. Each component below fixes the bottleneck the previous step created.

---

# The whole picture

```
   client
    │
    ▼
   DNS ─────────────▶ CDN            static assets (js, css, img, video)
    │
    ▼
  ┌────────────────────────────────┐
  │        LOAD BALANCER           │  public VIP · health checks · L4/L7
  └───────┬──────────┬──────────┬──┘
          ▼          ▼          ▼
      ┌───────┐  ┌───────┐  ┌───────┐
      │ WEB 1 │  │ WEB 2 │  │ WEB N │   stateless, autoscaled
      └───┬───┘  └───┬───┘  └───┬───┘
          └──────────┼──────────┘
        ┌────────────┼────────────┬──────────────┐
        ▼            ▼            ▼              ▼
   ┌─────────┐  ┌─────────┐  ┌──────────┐  ┌────────────┐
   │  CACHE  │  │ SESSION │  │  QUEUE   │  │  SEARCH /  │
   │ (Redis) │  │  STORE  │  │ ─▶ worker│  │  ANALYTICS │
   └────┬────┘  └─────────┘  └──────────┘  └────────────┘
        │ cache miss
        ▼
   ┌──────────────┐   replication   ┌───────────┐  ┌───────────┐
   │  MASTER DB   │ ──────────────▶ │  SLAVE 1  │  │  SLAVE 2  │
   │   (writes)   │                 │  (reads)  │  │  (reads)  │
   └──────────────┘                 └───────────┘  └───────────┘
```

| Bottleneck                             | What you add                     |
| -------------------------------------- | -------------------------------- |
| One server is maxed out                | Split web tier and data tier     |
| Server dies, site dies                 | Load balancer + more web servers |
| Reads are drowning the DB              | Read replicas                    |
| Same queries hit the DB repeatedly     | Cache                            |
| Users far away see lag                 | CDN                              |
| Web tier cannot autoscale              | Move session out, go stateless   |
| Region-wide outage                     | Multiple data centers            |
| Slow work blocks the response          | Message queue + workers          |
| Writes or data size exceed one machine | Sharding                         |

---

# Computer basics

Data is bits (0/1); 8 bits = 1 byte. A computer keeps data in layers that trade speed for size:

| Layer             | Speed            | Persists? | Note                                         |
| ----------------- | ---------------- | --------- | -------------------------------------------- |
| CPU cache (L1–L3) | ~1–10 ns         | No        | Tiny, holds the hottest data next to the CPU |
| RAM               | ~100 ns          | No        | Running programs and their data              |
| SSD               | ~100 µs          | Yes       | Fast disk, no moving parts                   |
| HDD               | ~10 ms           | Yes       | Cheap, slow random reads                     |
| Network (cross-region) | ~50–150 ms  | —         | Why CDNs and multiple regions exist          |

The CPU fetches instructions from RAM and runs them; code is compiled or interpreted into machine code first. The motherboard connects everything.

---

# Design requirements

A system does three things with data: **move** it, **store** it, **transform** it. A good design is judged on:

- **Availability**: share of time the system is up. Measured in "nines".
- **Reliability**: does the right thing, consistently.
- **Fault tolerance**: keeps working when a part fails.
- **Redundancy**: spare copies so no single point of failure.
- **Throughput**: how much work per second (requests/s, queries/s, bytes/s).
- **Latency**: how long one request takes. Throughput is the width of the pipe, latency is its length.
- **Scalability / maintainability / efficiency**: grows with load, easy to change, not wasteful.

| Availability | Downtime per year |
| ------------ | ----------------- |
| 99%          | ~3.65 days        |
| 99.9%        | ~8.76 hours       |
| 99.99%       | ~52.6 minutes     |
| 99.999%      | ~5.26 minutes     |

**SLO** is the internal target ("99.9% uptime"); **SLA** is the contract with customers, with penalties if missed.

**CAP theorem**: a distributed system can only guarantee two of Consistency (everyone sees the latest write), Availability (every request gets a response), and Partition tolerance (survives network splits). Partitions always happen, so the real choice is **C or A during a partition**: CP for banking, AP for social feeds.

---

# Databases

|            | Relational (SQL / RDBMS)                | Non-relational (NoSQL)                     |
| ---------- | --------------------------------------- | ------------------------------------------ |
| Model      | Tables, rows, columns, joins            | Key-value, document, wide-column, graph    |
| Schema     | Fixed, enforced upfront                 | Flexible, per record                       |
| Guarantees | ACID transactions                       | Eventual consistency, often tunable        |
| Scaling    | Vertical first, sharding is manual work | Horizontal by design                       |
| Examples   | MySQL, Postgres, Oracle                 | Redis, DynamoDB, MongoDB, Cassandra, Neo4j |

Default to SQL. Move to NoSQL when you need single-digit-ms reads, the data is unstructured, you never join (only read and write whole objects), or the volume is too large for one machine.

NoSQL types:

- **Key-value** (Redis, DynamoDB): lookup by exact key. Sessions, cache, feature flags.
- **Document** (MongoDB, CouchDB): query fields inside a JSON doc. Profiles, catalogs.
- **Wide-column** (Cassandra, HBase): partition key + sort key. Time series, event logs.
- **Graph** (Neo4j): query relationships. Social graph, fraud rings.

> Real systems are polyglot: transactional data in Postgres, sessions in Redis, event logs in Cassandra. Pick per access pattern.

---

# Scaling: vertical vs horizontal

```
 VERTICAL (scale up)              HORIZONTAL (scale out)

   ┌──────────┐                   ┌────┐ ┌────┐ ┌────┐ ┌────┐
   │  bigger  │  8 → 64 GB        │ 8G │ │ 8G │ │ 8G │ │ 8G │
   │  server  │  4 → 32 cores     └────┘ └────┘ └────┘ └────┘
   └──────────┘                   many boxes behind a LB
```

|              | Vertical (scale up)   | Horizontal (scale out)         |
| ------------ | --------------------- | ------------------------------ |
| What changes | Nothing in the app    | Needs a LB and a stateless app |
| Ceiling      | One machine's max     | Add nodes as needed            |
| A node dies  | Site goes down        | Pool absorbs it                |
| Cost         | Super-linear          | Roughly linear                 |
| Use when     | Small scale, early on | Any real scale                 |

Vertical is the correct first move: one config change, no code. It runs out on two counts, a hardware ceiling and no failover. Everything below assumes horizontal.

---

# Proxies

A proxy is a middleman between client and server.

- **Forward proxy**: sits in front of **clients** and hides them from servers. VPNs, corporate web filters, bypassing geo-blocks.
- **Reverse proxy**: sits in front of **servers** and hides them from clients. Load balancing, TLS termination, caching, compression, security (Nginx, CDNs, API gateways).

A load balancer is a specialised reverse proxy.

---

# Load balancers

Sits behind a public IP and spreads traffic across a pool of servers. Web servers keep private IPs only, so clients never reach them directly.

```
              public IP
   clients ──────────────▶ ┌───────────────┐
                           │ LOAD BALANCER │
                           └───┬───────┬───┘
                    private IP │       │ private IP
                        ┌──────▼──┐ ┌──▼──────┐
                        │  WEB 1  │ │  WEB 2  │
                        └─────────┘ └─────────┘
                     health check every few seconds:
                     failing server is pulled from the pool
```

What you get:

- Spread load across the pool.
- Failover: a server failing health checks is pulled out.
- Zero-downtime deploy: drain one server, deploy, put it back.
- Security: servers are unreachable except through the LB.

| Layer            | Sees                              | Use for                                                     |
| ---------------- | --------------------------------- | ----------------------------------------------------------- |
| L4 (transport)   | IP, port, TCP/UDP                 | Raw throughput, non-HTTP protocols                          |
| L7 (application) | HTTP path, host, headers, cookies | Route `/api` vs `/static`, TLS termination, sticky sessions |

Routing:

- **Round robin**: default when servers are identical.
- **Weighted round robin**: servers have different capacity.
- **Least connections**: long-lived or uneven requests.
- **Hash on IP or key**: same user to same server, helps cache locality.
- **Geo / latency-based**: send the user to the closest or fastest server; more complex, but cuts latency and keeps working if a region goes down.
- **Weighted least connections**: least connections, scaled by each server's capacity.
- **Least response time**: pick the server with the fastest recent responses and fewest active connections.
- **Random**: pick any server at random; simple and fine when the pool is large and uniform.
- **Power of two choices**: pick two servers at random, send to the less loaded one; near-optimal at very low cost.
- **Consistent hashing**: hash keys onto a ring so adding or removing a server only moves a small slice of users.
- **Resource-based**: servers report CPU/memory and the LB sends traffic to the one with the most headroom.
- **Content-based (L7)**: route by URL path, host, or header, e.g. `/api` to API servers, `/images` to static servers.
- **Sticky sessions**: pin a user to one server via a cookie so in-memory session data stays valid.

Load balancers in the wild:

| Load balancer                    | Kind              | One-liner                                                             |
| -------------------------------- | ----------------- | --------------------------------------------------------------------- |
| **Nginx**                        | Software, L4/L7   | Web server plus reverse proxy; the most common LB in front of apps.   |
| **HAProxy**                      | Software, L4/L7   | Dedicated, very fast LB; the go-to when LB is its only job.           |
| **Envoy**                        | Software, L7      | Modern proxy built for microservices; the data plane of Istio.        |
| **Traefik**                      | Software, L7      | Auto-discovers Docker/Kubernetes services and configures itself.      |
| **AWS ALB**                      | Cloud managed, L7 | HTTP/HTTPS routing by path, host, or header.                          |
| **AWS NLB**                      | Cloud managed, L4 | TCP/UDP at millions of requests per second, static IP.                |
| **GCP Cloud Load Balancing**     | Cloud managed     | One global anycast IP routing users to the nearest healthy region.    |
| **Azure Load Balancer / App Gateway** | Cloud managed | L4 and L7 equivalents on Azure.                                       |
| **Kubernetes Service / Ingress** | Platform          | Service spreads pod traffic (L4); Ingress routes HTTP into the cluster (L7). |
| **Cloudflare LB**                | Edge / CDN        | Balances across origins at the edge, before traffic reaches you.      |
| **DNS round robin / Route 53**   | DNS-level         | Returns different IPs per lookup; cheap but slow to react to failure. |
| **F5 BIG-IP / Citrix ADC**       | Hardware          | Physical appliances in enterprise data centers; costly but powerful.  |

---

# Database replication

One master takes all writes. Slaves (replicas) copy the master's write log and serve reads. Real traffic is read-heavy, often around 100 reads per write, so this is usually the first fix for a struggling database.

```
                     writes
   client ──────────────────────▶ ┌──────────┐
                                  │  MASTER  │
                                  └────┬─────┘
                    replication log    │
                        ┌──────────────┼──────────────┐
                        ▼              ▼              ▼
                   ┌─────────┐   ┌─────────┐   ┌─────────┐
                   │ SLAVE 1 │   │ SLAVE 2 │   │ SLAVE 3 │
                   └─────────┘   └─────────┘   └─────────┘
                        ▲              ▲              ▲
   client ──────────────┴──────────────┴──────────────┘
                              reads
```

What you get:

- Performance: reads scale out.
- Reliability: data survives one disk.
- Availability: reads still work while a node is down.

Failure handling:

- One slave dies: reads go to the remaining slaves.
- All slaves die: reads temporarily hit the master.
- Master dies: promote a slave, repoint writes, replay missing writes from the log.

|               | Sync                                     | Async (default)                      |
| ------------- | ---------------------------------------- | ------------------------------------ |
| Write returns | After replicas acknowledge               | After the master writes              |
| Speed         | Slower                                   | Fast                                 |
| Replica lag   | None                                     | Milliseconds to seconds              |
| Risk          | Write latency, blocked on a slow replica | Stale reads, lost writes on failover |

Async lag causes the **read-your-own-writes** bug: a user posts a comment, the read lands on a stale replica, and the comment looks like it vanished. Fix by routing recently written keys to the master, or pinning that user to the master for a short window.

---

# Cache

A small in-memory store (Redis, Memcached) in front of the database that absorbs repeated reads.

```
   1. read      ┌───────┐  hit → return immediately
   web ────────▶│ CACHE │
                └───┬───┘  miss
                    │ 2. query
                    ▼
                ┌───────┐
                │  DB   │
                └───┬───┘
                    │ 3. write into cache with a TTL, then return
                    └──────────────▶ CACHE
```

| Pattern                    | Flow                           | Trade-off                            |
| -------------------------- | ------------------------------ | ------------------------------------ |
| Cache-aside (read-through) | Miss, read DB, fill cache      | Default. First request pays the miss |
| Write-through              | Write cache and DB together    | Consistent, slower writes            |
| Write-back                 | Write cache, flush to DB later | Fast writes, can lose data on crash  |

Considerations:

- Cache data that is read often and written rarely. Caching volatile data just adds a hop.
- Always set a TTL. Too short loses hit rate, too long serves stale data.
- Cache and DB are written separately, so invalidate on write or accept a known stale window.
- Eviction: LRU by default, LFU for stable hot sets, FIFO.
- A dead cache sends 100% of traffic to the DB. Cluster it across zones.
- Stampede: a hot key expires and every request misses at once. Lock the refill, or jitter TTLs.
- Hot key: one key saturates a node. Replicate it, or add a small local cache.

---

# CDN (Content Delivery Network)

Edge servers spread across regions that cache static content close to users. The first request pulls from your origin and caches at the edge; later requests in that region are served locally.

Considerations:

- Cost: billed per GB, so caching rarely requested assets is waste.
- Expiry: too short kills hit rate, too long serves stale files.
- Invalidation: purge API, or versioned URLs (`app.a1b2c3.js`), which can never go stale.
- Fallback: client should detect CDN failure and fall back to the origin.
- Do not cache per-user or dynamic responses.

---

# Stateless web tier

|                  | Stateful                                     | Stateless                        |
| ---------------- | -------------------------------------------- | -------------------------------- |
| Session lives in | The server's memory                          | A shared store (Redis, DynamoDB) |
| Routing          | Sticky, same user must reach the same server | Any request to any server        |
| Server dies      | That user's session is lost                  | Nothing is lost                  |
| Autoscaling      | Awkward, sticky sessions fight the LB        | Add and remove servers freely    |

```
 STATEFUL (avoid)                 STATELESS (want)

  user A ──▶ WEB 1 [A's session]   user A ──▶ any WEB ──┐
  user B ──▶ WEB 2 [B's session]   user B ──▶ any WEB ──┤
             ▲                                          ▼
       must always come back            ┌─────────────────────┐
       to the same server               │ SHARED STATE STORE  │
                                        └─────────────────────┘
```

Moving state out of the web servers is what makes horizontal scaling work. Keep every web server interchangeable and all state in the data tier.

---

# Multiple data centers

GeoDNS routes users to their nearest region. This cuts latency and lets you survive losing a whole data center by failing traffic over.

```
   US users ──▶ GeoDNS ──▶ ┌──────────────┐
                           │  DC 1 (US)   │
                           └──────┬───────┘
                                  │ cross-region data sync
                           ┌──────▼───────┐
   EU users ──▶ GeoDNS ──▶ │  DC 2 (EU)   │
                           └──────────────┘
```

Challenges:

- Traffic redirection: GeoDNS plus health checks. DNS TTLs mean failover is not instant.
- Data synchronization: cross-region replication is slow, so consistency becomes a design decision.
- Test and deployment: every region must be tested and rolled out gradually, not all at once.

---

# Message queue

A durable buffer between producers and consumers. Producers (publishers) push messages onto the queue; consumers (subscribers) pull them off and do the work on their own schedule.

```
                ┌────────────────────────────┐ ──▶ worker 1
   web ────────▶│  QUEUE  [m4][m3][m2][m1]   │ ──▶ worker 2
  (producer)    └────────────────────────────┘ ──▶ worker 3
                                                     (consumers)
                                                          │ keeps failing
                                                          ▼
                                                 ┌──────────────────┐
                                                 │ DEAD LETTER QUEUE│
                                                 └──────────────────┘
```

Why it helps:

- Decoupling: producer and consumer scale, deploy, and fail independently.
- Buffering: a traffic spike grows the queue instead of dropping requests.
- Async work: slow jobs (thumbnails, emails, invoices) leave the request path.
- Retries: failed messages are redelivered. Poison messages go to a dead-letter queue.

Delivery is usually at-least-once, so consumers must be **idempotent**: handling the same message twice must be harmless. Strict global ordering costs throughput, so most systems only order per key or partition.

---

# Database scaling

Replicas fix read load. When writes or raw data size are the problem, there are two moves.

|        | Vertical                         | Sharding (horizontal)                   |
| ------ | -------------------------------- | --------------------------------------- |
| Move   | Bigger machine (disk, CPU, RAM)  | Split rows across N databases           |
| Cost   | Rises steeply                    | Linear in commodity nodes               |
| Limits | Hardware ceiling, still one SPOF | Needs a shard key and app-level routing |

Each shard holds a disjoint slice of the rows, picked by hashing a **shard key**.

```
   user_id ──▶ hash(user_id) % 4 ──▶
             ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
             │ shard0 │ │ shard1 │ │ shard2 │ │ shard3 │
             └────────┘ └────────┘ └────────┘ └────────┘
              users     users       users      users
              0,4,8..   1,5,9..     2,6,10..   3,7,11..
```

The shard key is the whole design decision. It has to spread data evenly and match how you query, since any query without it fans out to every shard.

Challenges:

- **Resharding**: changing `n` in `% n` remaps nearly every key. Use consistent hashing, or virtual shards mapped to physical nodes.
- **Celebrity / hotspot**: one popular key sends all traffic to one shard. Give it a dedicated shard, or suffix the key to spread it.
- **Joins and denormalization**: cross-shard joins are impractical. Denormalize and duplicate so each query hits one shard.

Try the cheap options first: cache harder, push reads to replicas, archive cold rows, and move logs, sessions, and analytics to a NoSQL store.

---

# Back-of-the-envelope estimation

Rough numbers so you can size QPS, storage, and latency in an interview. Order of magnitude is enough. Round freely: 86400 seconds/day becomes 10^5.

## Powers of 2

1 byte = 8 bits. ASCII char = 1 byte. Unicode is 2 to 4 bytes.

| Power | Approx        | Name |
| ----- | ------------- | ---- |
| 2^10  | 1 thousand    | 1 KB |
| 2^20  | 1 million     | 1 MB |
| 2^30  | 1 billion     | 1 GB |
| 2^40  | 1 trillion    | 1 TB |
| 2^50  | 1 quadrillion | 1 PB |

Time shortcuts:

- 1 day ≈ 10^5 seconds (86400).
- 1 month ≈ 2.5 million seconds.
- 1 year ≈ 3 × 10^7 seconds.

## Latency numbers (2026)

Memorize the jumps, not the exact ns. Each row is roughly 10x to 100x slower than the one above it.

| Operation                         | Time   | Note                                 |
| --------------------------------- | ------ | ------------------------------------ |
| L1 cache                          | 1 ns   | Fastest CPU-local memory             |
| Branch mispredict                 | 3 ns   | Pipeline flush                       |
| L2 cache                          | 3 ns   | Per-core mid-level cache             |
| Mutex lock/unlock                 | 20 ns  | Uncontended, no syscall              |
| Main memory (DDR5)                | 80 ns  | After a cache miss                   |
| Compress 1 KB (LZ4/Snappy)        | 2 µs   | In-memory                            |
| Send 2 KB over 10 GbE             | 2 µs   | Includes TCP/kernel overhead         |
| Read 1 MB sequentially from RAM   | 20 µs  | DRAM bandwidth bound                 |
| Same-datacenter RTT               | 300 µs | Typical service-to-service TCP       |
| HDD seek                          | 5 ms   | 7200 RPM. NVMe random read is ~15 µs |
| Read 1 MB sequentially from 1 GbE | 8 ms   | ~125 MB/s                            |
| Read 1 MB sequentially from HDD   | 15 ms  | Same 1 MB from NVMe ≈ 150 µs         |
| US West → Europe → US West        | 130 ms | Speed of light in fiber              |

What this implies in a design:

- Memory is cheap. Disk is not. Cache before you scale the DB.
- A same-DC RPC is ~300 µs. A few hops are fine. Dozens of serial hops are not.
- Cross-region is ~100 ms. Keep it off the user-facing critical path if you can.
- Sequential reads crush random seeks. Batch, scan, and sequential logs beat point lookups on disk.

## Availability (nines)

| Availability    | Downtime per year |
| --------------- | ----------------- |
| 99% (two nines) | 3.65 days         |
| 99.9% (three)   | 8.77 hours        |
| 99.99% (four)   | 52.6 minutes      |
| 99.999% (five)  | 5.26 minutes      |

Each extra nine is expensive. Say which one you are targeting before you add multi-DC.

## What you actually compute

Three numbers, in this order:

1. **QPS.** `avg QPS = DAU × requests per user per day / 10^5`. Peak is usually 2× to 3× average.
2. **Storage.** `users × bytes per write × writes per day × retention`. Add a 20 to 30% overhead for indexes.
3. **Bandwidth.** `QPS × payload size`. Split read vs write. CDN absorbs most static bytes.

Worked sketch, 10M DAU, 10 requests/user/day, 1 KB written per user per day, keep 5 years:

```
avg QPS  = 10M × 10 / 10^5 = 1000
peak QPS = 2× to 3×        ≈ 2000 to 3000

storage  = 10M × 1 KB × 365 × 5
         ≈ 18 TB  (+ indexes ≈ 25 TB)
```

Then map those to boxes: if one MySQL primary handles ~1k to 5k write QPS, this write load still fits one primary plus replicas. If writes were 50k QPS, you shard.

Typical capacities to quote (order of magnitude, depends on payload):

- Web server: a few thousand QPS.
- Redis: 100k+ QPS.
- MySQL primary: ~1k to 5k writes/s, more for reads.
- Commodity disk: a few hundred MB/s sequential. Random HDD IOPS are tiny; NVMe is tens of thousands.

---

# Interview framework

A system design interview is a collaborative design session, not a quiz with one right answer. This 4-step flow keeps a 45-minute interview focused and on time.

```
   0             ~10             ~25                       ~40       45 min
   ├──────────────┼───────────────┼─────────────────────────┼─────────┤
   │   1. Scope   │ 2. High-level │      3. Deep dive       │ 4. Wrap │
   │  (3–10 min)  │  (10–15 min)  │      (10–25 min)        │(3–5 min)│
```

| Step                     | Time      | Goal                                                                      |
| ------------------------ | --------- | ------------------------------------------------------------------------- |
| **1. Understand scope**  | 3–10 min  | Ask clarifying questions before drawing. Agree on requirements and scale. |
| **2. High-level design** | 10–15 min | Sketch core boxes, APIs, and data flow. Get buy-in from the interviewer.  |
| **3. Design deep dive**  | 10–25 min | Zoom into 1–2 hard components, bottlenecks, and trade-offs.               |
| **4. Wrap up**           | 3–5 min   | Summarize, call out bottlenecks, ops, error cases, and next improvements. |

## Step 1: Understand the problem and scope

Slow down and remove ambiguity. Write down the key assumptions where both of you can see them.

- Which specific features are in scope (and what is out of scope)?
- Who are the users, how many (DAU), and what growth is expected (3, 6, 12 months)?
- Read-heavy or write-heavy? Latency vs consistency expectations?
- Any existing stack, services, or constraints you can reuse?

## Step 2: High-level design and buy-in

Draft a blueprint first, not every detail. Treat the interviewer as a teammate and check in before moving on.

- Sketch core components: clients, APIs, load balancer, services, cache, DB, queues, CDN.
- Trace 1–2 main use cases end to end to verify the design works.
- Run a quick back-of-the-envelope estimate (QPS, storage, bandwidth) to sanity-check scale.
- Adjust the box diagram if the interviewer pushes back or adds a constraint.

## Step 3: Design deep dive

You cannot design every piece in depth in 45 minutes. Pick the 1–2 parts that matter most with the interviewer and go deep there.

- Identify bottlenecks and single points of failure.
- Discuss options and trade-offs (e.g. SQL vs NoSQL, sharding key, caching strategy, sync vs async).
- Cover edge cases, failures, and scaling at higher load.
- Watch the clock so you do not get trapped on a minor component.

## Step 4: Wrap up

Close cleanly instead of trailing off when time runs out.

- Recap the design and why the key choices were made.
- Call out remaining bottlenecks and what you would improve with more time.
- Mention ops briefly: metrics, logging, error handling, and gradual rollout.
- Mention how you would scale if traffic grew 10×.

## Do vs don't

| Do                                            | Don't                                        |
| --------------------------------------------- | -------------------------------------------- |
| Clarify assumptions before designing          | Jump straight into drawing a solution        |
| Think out loud and share your reasoning       | Work quietly in silence                      |
| Offer multiple approaches and trade-offs      | Fixate on a single "right" answer            |
| Lock down high-level first, then zoom in      | Get bogged down in low-level details early   |
| Treat the interviewer as a teammate and adapt | Ignore hints or defend a rigid design        |
| Talk through a snag and pivot                 | Give up when stuck                           |

---

# Networking basics

- **IP address**: a machine's address. IPv4 is 32-bit (`192.168.1.1`, ~4.3B addresses), IPv6 is 128-bit. Public IPs are reachable on the internet; private ones (`10.x`, `192.168.x`) only inside a network.
- **Packet**: data is split into packets, each with an IP header (source, destination) and a payload.
- **Port**: picks which app on the machine gets the packet. 80 HTTP, 443 HTTPS, 22 SSH, 5432 Postgres, 6379 Redis.
- **DNS**: turns `example.com` into an IP. Records: **A** (IPv4), **AAAA** (IPv6), **CNAME** (alias), **MX** (mail), **NS** (name server). Answers are cached for their TTL.

|             | TCP                                 | UDP                              |
| ----------- | ----------------------------------- | -------------------------------- |
| Connection  | Handshake first (SYN, SYN-ACK, ACK) | None, just send                  |
| Guarantees  | Ordered, reliable, retransmits      | No order, no delivery guarantee  |
| Speed       | Slower                              | Faster                           |
| Used for    | Web, email, file transfer, DB       | Video calls, gaming, DNS, streaming |

What happens when you open a URL: DNS lookup → TCP handshake → TLS handshake (HTTPS) → HTTP request → server response → browser renders.

---

# Application protocols

| Protocol        | One-liner                                                                  |
| --------------- | -------------------------------------------------------------------------- |
| **HTTP/HTTPS**  | Request-response over TCP; HTTPS adds TLS encryption. The web's default.   |
| **WebSocket**   | Starts as HTTP, upgrades to a persistent two-way connection. Chat, live updates. |
| **SSE**         | Server pushes a one-way stream to the client over HTTP. Notifications, feeds. |
| **gRPC**        | RPC over HTTP/2 with Protocol Buffers; fast, typed. Service-to-service.    |
| **AMQP / MQTT** | Messaging protocols; AMQP for brokers (RabbitMQ), MQTT for lightweight IoT. |
| **SMTP**        | Sends email.                                                               |
| **IMAP / POP3** | Reads email; IMAP keeps it on the server and syncs, POP3 downloads it.     |
| **FTP / SFTP**  | File transfer; SFTP runs over SSH so it's encrypted.                       |
| **WebRTC**      | Peer-to-peer audio/video/data in the browser, usually over UDP.            |

HTTP versions: **1.1** one request at a time per connection; **2** multiplexes many requests on one connection; **3** runs on QUIC (UDP) to avoid TCP head-of-line blocking.

HTTP methods: **GET** read, **POST** create, **PUT** replace, **PATCH** partial update, **DELETE** remove.

Status codes:

- **2xx success**: 200 OK, 201 Created, 204 No Content.
- **3xx redirect**: 301 Moved Permanently, 304 Not Modified.
- **4xx client error**: 400 Bad Request, 401 Unauthorized (not logged in), 403 Forbidden (no permission), 404 Not Found, 409 Conflict, 429 Too Many Requests.
- **5xx server error**: 500 Internal Error, 502 Bad Gateway, 503 Unavailable, 504 Gateway Timeout.

---

# API types

An API is a contract: how one piece of software asks another for data or actions, without knowing its internals.

| Style         | Format / transport        | Strength                                  | Use for                              |
| ------------- | ------------------------- | ----------------------------------------- | ------------------------------------ |
| **REST**      | JSON over HTTP            | Simple, cacheable, stateless, universal   | Most public and web APIs             |
| **GraphQL**   | One endpoint, client writes the query | Fetch exactly what you need, no over/under-fetching | Complex UIs, mobile apps |
| **gRPC**      | Protobuf over HTTP/2      | Fast, typed, streaming                    | Internal microservice calls          |
| **SOAP**      | XML with strict contract (WSDL) | Formal, built-in standards for security | Legacy enterprise, banking          |
| **WebSocket** | Persistent two-way socket | Real-time both directions                 | Chat, multiplayer, live dashboards   |
| **Webhook**   | Server calls *your* URL on an event | No polling needed                | Payment events (Stripe), Git pushes  |

By audience:

- **Public (open)**: anyone can use, often with an API key.
- **Partner**: shared with specific business partners.
- **Internal (private)**: only used inside the company.
- **Composite**: bundles several calls into one request.

---

# API design

- **Resources as nouns, plural**: `/users`, `/users/123/orders`, not `/getUser`.
- **Methods map to CRUD**: `GET /users`, `POST /users`, `PATCH /users/123`, `DELETE /users/123`.
- **Idempotency**: GET, PUT, DELETE are safe to retry; POST isn't, so send an `Idempotency-Key` header for payments and orders.
- **Pagination**: offset/limit (`?page=2&limit=20`) is simple; cursor-based (`?after=abc`) stays correct when data changes and scales better.
- **Filter and sort** with query params: `?status=active&sort=-created_at`.
- **Consistent errors**: correct status code plus a body like `{ "error": "...", "code": "..." }`.
- **Backward compatibility**: add fields freely, never remove or rename them without a new version.
- **Stateless**: every request carries what it needs (e.g. the auth token).
- **GraphQL**: design the schema around client needs; queries read, mutations write; limit query depth to avoid expensive requests.

---

# API lifecycle

An API goes through a predictable lifecycle. It starts with **design**: pick the resources, endpoints, request/response shapes, auth, and error format, and write them down as a contract (usually an OpenAPI spec) before any code. Next comes **development**, where the team builds against that contract, often with mock servers so frontend and backend can work in parallel. **Testing** covers unit, integration, contract, and load tests, so the API does what the spec says and holds up under traffic. **Deployment** ships it behind an API gateway that handles auth, rate limiting, and routing, usually rolled out gradually (canary or blue-green). Once live, **monitoring** tracks latency, error rates, and usage. **Versioning** (`/v1`, `/v2`, or a header) lets the API change without breaking existing clients. Finally, **deprecation and retirement** announce a sunset date, move clients to the new version, then switch the old one off.

```
design → develop → test → deploy → monitor → version → deprecate → retire
   ▲                                              │
   └──────────── feedback from usage ─────────────┘
```

---

# API security

**Authentication** = who are you. **Authorization** = what are you allowed to do.

Authentication methods:

- **Basic auth**: username and password in every request (base64, not encrypted); only over HTTPS, rarely used now.
- **API key**: a static secret per app; easy, but no user identity and hard to rotate.
- **Bearer token**: `Authorization: Bearer <token>`; whoever holds the token gets in.
- **JWT**: a signed token carrying user claims; the server verifies it without a DB lookup (stateless).
- **Access + refresh tokens**: short-lived access token for requests, long-lived refresh token to get a new one.
- **OAuth 2.0**: lets an app act on your behalf without your password ("Log in with Google").
- **SSO (SAML / OpenID Connect)**: log in once, access many apps.

Authorization models:

- **RBAC**: permissions by role (admin, editor, viewer).
- **ABAC**: rules on attributes (department, time, location).
- **ACL**: a list of who can access each specific resource.

Common attacks and defences:

- **Rate limiting**: stops abuse and DoS (see next section).
- **CORS**: browser rule for which other origins may call your API.
- **SQL injection**: attacker sneaks SQL into input; use parameterised queries.
- **XSS**: attacker injects scripts into your pages; escape output, set a Content Security Policy.
- **CSRF**: tricks a logged-in user's browser into sending a request; use CSRF tokens and SameSite cookies.
- **Firewall / WAF**: block bad traffic by IP, port, or request pattern.
- **HTTPS everywhere, validate all input, least privilege, never log secrets.**

---

# Rate limiting

Caps how many requests a client (user, IP, API key) can make in a time window. Protects against abuse and DoS, controls cost on paid third-party APIs, and stops one noisy client from starving everyone else.

```
                    ┌──────────────────┐  allowed   ┌─────────────┐
   client ─────────▶│   RATE LIMITER   │──────────▶ │ API SERVERS │
                    │ (API gateway or  │            └─────────────┘
                    │   middleware)    │
                    └────────┬─────────┘
               over limit    │      counters per key
   ◀── 429 Too Many Requests │      ┌─────────────┐
       + Retry-After         └─────▶│    REDIS    │  INCR + EXPIRE, fast, shared
                                    └─────────────┘
```

Where it lives: server side, usually in the API gateway. Never trust a client-side limit. Rules look like "user X: 5 posts/second" or "IP Y: 100 logins/hour".

## Token bucket (most asked, most used)

A bucket holds up to `capacity` tokens. A refiller adds `rate` tokens per second, and tokens that would overflow a full bucket are discarded. Each request takes one token. If the bucket is empty, the request is rejected.

```
          refill: r tokens/sec
                  │
                  ▼
            ┌───────────┐
            │ ● ● ● ●   │  capacity = 4
            └─────┬─────┘
                  │ request takes 1 token
        token? ───┴─── yes ──▶ forward request
                   │
                   no ──▶ drop (429)
```

```python
def allow(key):
    tokens, last = redis.get(key)                     # store two values per key
    now = time.now()
    tokens = min(capacity, tokens + (now - last) * rate)  # lazy refill, no timer
    if tokens < 1:
        return False
    redis.set(key, (tokens - 1, now))
    return True
```

- Two parameters: **bucket size** (how big a burst you allow) and **refill rate** (the sustained rate).
- Pros: simple, memory-light, and **allows short bursts** as long as the average stays under the limit.
- Cons: tuning both parameters correctly is tricky.
- Used by: Amazon, Stripe. Usually the default answer in an interview.

## Leaky bucket

Requests go into a FIFO queue. They "leak" out to the server at a fixed rate. If the queue is full, new requests are dropped.

```
   requests ──▶ ┌─────────────┐
                │ [r][r][r]   │ queue (bucket size)
                └──────┬──────┘   full? ──▶ drop
                       │ fixed outflow rate
                       ▼
                    server
```

- Pros: perfectly **smooth, constant output rate**. Good when the downstream needs a steady pace.
- Cons: a burst fills the queue with old requests, and newer ones get dropped. No bursts allowed.
- Used by: Shopify, and in network traffic shaping.

## Fixed window counter

Split time into fixed windows (for example, one minute). Keep a counter per window. Each request increments it, and once it passes the limit, reject until the next window starts.

```
   limit = 5/min
   |  12:00 - 12:01  |  12:01 - 12:02  |
   |  ✓ ✓ ✓ ✓ ✓ ✗ ✗  |  ✓ ✓ ...        |
                  ▲ counter resets at the boundary
```

- Pros: simplest option, one `INCR` + `EXPIRE` in Redis, very little memory.
- Cons: **boundary burst**. 5 requests at 12:00:59 and 5 more at 12:01:00 means 10 requests in 2 seconds, which is double the limit.

## Sliding window log

Store the timestamp of every request (a Redis sorted set). On each request, drop timestamps older than `now - window`. If the remaining count is under the limit, allow the request and add its timestamp.

```
   window = last 60s, limit = 3
   log: [12:00:05, 12:00:30, 12:00:50]   new request at 12:01:10
        remove < 12:00:10  ──▶ [12:00:30, 12:00:50]  count 2 < 3 ──▶ allow
```

- Pros: **exactly accurate**. No boundary problem.
- Cons: **memory heavy**, because you store every timestamp, rejected ones included.

## Sliding window counter (the accurate, cheap compromise)

Fixed window counters plus weighting. Estimate the rolling count from the current window's count and a weighted share of the previous window's count.

```
   limit = 7/min, request arrives 30% into the current minute

   | previous min: 5 |  current min: 3  |
                      ▲ 30% in

   estimate = 3 + 5 × (1 - 0.30) = 3 + 3.5 = 6.5  →  under 7, allow
```

- Pros: smooths out the boundary burst, and only needs 2 counters per key.
- Cons: an approximation, because it assumes the previous window's requests were evenly spread. In practice that's close enough (Cloudflare measured about 0.003% of requests wrongly allowed or limited).
- Used by: Cloudflare.

## Quick comparison

| Algorithm              | Bursts            | Memory      | Accuracy               | Pick when                          |
| ---------------------- | ----------------- | ----------- | ---------------------- | ---------------------------------- |
| Token bucket           | Yes, up to size   | Low         | Good                   | General API limits (default)       |
| Leaky bucket           | No, smoothed out  | Low (queue) | Good                   | Downstream needs a steady rate     |
| Fixed window counter   | 2× at boundaries  | Lowest      | Weak at edges          | Simple quotas, rough limits        |
| Sliding window log     | No                | High        | Exact                  | Low volume, must be precise        |
| Sliding window counter | Mostly smoothed   | Low         | Very close             | High scale and accurate enough     |

Also worth knowing: **GCRA** (Generic Cell Rate Algorithm) is a token bucket that stores only one timestamp per key, the "theoretical arrival time". It's used by redis-cell and some API gateways.

## Distributed rate limiting (common follow-ups)

- **Shared counters**: with many limiter nodes, keep counters in a central Redis so every node sees the same count.
- **Race condition**: "read count, check, write" from two nodes can both pass. Make it atomic with a **Lua script** in Redis, or `INCR`, which is already atomic.
- **Latency**: a Redis hop per request adds up. Some designs keep a local counter and sync to Redis periodically, trading accuracy for speed.
- **Response**: return `429` with headers `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `Retry-After` so clients can back off.
- **Hard vs soft**: hard limits never let requests through over the limit. Soft limits allow a small overshoot.
- **Rejected requests**: drop them, or push them to a queue to process later (orders, for example).

---

# Revision checklist

- Web tier stateless, state in a shared store.
- Redundancy at every tier, no single point of failure.
- Cache aggressively, static assets on a CDN.
- Reads scale with replicas, writes scale with sharding.
- Split tiers into services so each scales on its own.
- Multiple data centers once availability demands it.
- Monitor host, aggregate, and business metrics. Automate deploys.
- Estimate QPS, storage, and bandwidth before drawing extra boxes.
- Know your nines and pick C or A under a partition (CAP).
- Follow the 4-step flow (45 min): scope → high-level & buy-in → deep dive → wrap up.
- Clarify first, think aloud, weigh trade-offs, and collaborate instead of jumping straight to boxes.
- REST by default, GraphQL for flexible clients, gRPC between services, WebSocket for real time.
- APIs: contract first, nouns + HTTP methods, cursor pagination, idempotency keys, version instead of breaking clients.
- Authenticate (JWT/OAuth), authorize (RBAC), and defend (HTTPS, input validation, CORS, rate limits).
- Rate limit at the gateway: token bucket by default, counters in Redis, atomic via Lua.
