# Concurrency Benchmark: Sequential vs Concurrent vs Async Agent Loop

## The Core Equation

| Pattern | Tool Time Formula | Expected Time | Actual Time |
|---------|-------------------|---------------|-------------|
| **Sequential** | sum(2.0, 1.5, 0.5) | 4.0s | ~4.0s |
| **Concurrent** (asyncio.gather) | max(2.0, 1.5, 0.5) | 2.0s | ~2.0s |
| **Async Agent Loop** | plan + max(tools) + synthesis | ~6.0s | ~6.0s |
| **Sync Agent Loop** | plan + sum(tools) + synthesis | ~8.0s | ~8.0s |

## Tool Execution Timelines

### Sequential (sequential_tools.py)

```
t=0                                      t=4.0s
web_search   |############ 2.0s |
database     |                  |######## 1.5s |
calculation  |                                  |### 0.5s |
             0        1        2        3       4
```

Total: 2.0 + 1.5 + 0.5 = **4.0 seconds**

### Concurrent (concurrent_tools.py)

```
t=0                   t=2.0s
web_search   |############ 2.0s |
database     |########  1.5s    |
calculation  |###  0.5s         |
             0        1        2
```

Total: max(2.0, 1.5, 0.5) = **2.0 seconds**

### Speedup: 4.0 / 2.0 = **2.0x**

## Full Agent Loop Comparison

### Synchronous Agent Loop (async_agent_loop.py -- sync mode)

```
Phase        Duration    Timeline
------       --------    --------
plan         ~2.0s       [#### LLM call ####]
web_search    2.0s                            [########]
db_lookup     1.5s                                      [######]
calculation   0.5s                                              [##]
synthesize   ~2.0s                                                 [#### LLM ####]
             0    1    2    3    4    5    6    7    8
```

Total: ~2.0 + 4.0 + ~2.0 = **~8.0 seconds**

### Asynchronous Agent Loop (async_agent_loop.py -- async mode)

```
Phase         Duration    Timeline
------        --------    --------
plan          ~2.0s       [#### LLM call ####]
tools (all)    2.0s                            [########]
  web_search   2.0s                            [########]
  db_lookup    1.5s                            [######  ]
  calculation  0.5s                            [##      ]
synthesize    ~2.0s                                      [#### LLM ####]
              0    1    2    3    4    5    6
```

Total: ~2.0 + 2.0 + ~2.0 = **~6.0 seconds**

### Speedup: ~8.0 / ~6.0 = **~1.3x overall**

## Why the Overall Speedup Is Less Than 2x

The tool phase gets a 2x speedup (4.0s to 2.0s), but the LLM calls
(plan and synthesize) cannot be parallelized because they are sequential
dependencies:

- The plan must finish before tools can run (it decides WHICH tools)
- The tools must finish before synthesis can run (it uses their results)

The total speedup depends on the ratio of parallelizable work to
sequential work. This is Amdahl's Law in practice:

```
Speedup = 1 / (S + P/N)

Where:
  S = fraction of sequential work (LLM calls: ~4s / ~8s = 0.5)
  P = fraction of parallelizable work (tools: ~4s / ~8s = 0.5)
  N = degree of parallelism (3 tools)

Speedup = 1 / (0.5 + 0.5/3) = 1 / 0.667 = 1.5x (theoretical max)
```

## The ThreadPoolExecutor Bridge

Ollama HTTP API is synchronous -- it blocks while generating tokens.
asyncio requires non-blocking coroutines. The bridge is run_in_executor:

```python
async def async_generate(prompt, max_tokens=60):
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        executor,
        lambda: blocking_generate(
            prompt=prompt,
            max_tokens=max_tokens,
        ),
    )
    return result
```

This runs the blocking call in a separate thread, freeing the event
loop to process other coroutines (like concurrent tool calls).

## When Each Pattern Applies

| Scenario | Use | Why |
|----------|-----|-----|
| Single tool call | Sequential | No benefit from concurrency |
| 2+ independent tools | asyncio.gather | Time = max(tools) not sum |
| Tool B needs Tool A result | Sequential (chained) | Dependency prevents overlap |
| Web server with many requests | Async agent loop | Event loop handles multiple users |
| CPU-bound tools | multiprocessing | asyncio only helps with I/O waits |

## Files

- `sequential_tools.py` -- Three tools run one after another, total = sum
- `concurrent_tools.py` -- Same tools with asyncio.gather, total = max
- `async_agent_loop.py` -- Full agent loop comparing sync vs async execution
