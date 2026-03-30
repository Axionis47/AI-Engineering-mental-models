"""
Blocking LLM Response: The "Dead Silence" Problem

WHY THIS EXISTS:
This is how most tutorials teach you to call an LLM: send a prompt, wait
for the entire response, print it. Simple. But the user experience is
terrible -- they stare at a blank screen for seconds before anything appears.

THE PROBLEM:
With a blocking call, Time-to-First-Byte (TTFB) equals Time-to-Complete.
The user sees NOTHING until the model finishes generating every single token.
For a 200-token response at ~30 tokens/sec, that is 6+ seconds of silence.

RUN THIS:
    python blocking_response.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- The terminal sits empty while the model generates
- All text appears at once in a wall of text
- time_to_first_byte == total_time (they are the same!)
- Compare this with streaming_response.py to see the difference
"""

from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

PHASE_ROOT = Path(__file__).resolve().parents[1]
if str(PHASE_ROOT) not in sys.path:
    sys.path.append(str(PHASE_ROOT))

from stream_utils import blocking_generate


def demonstrate_blocking_response():
    """Show the 'dead silence' problem with blocking LLM calls."""
    print("=" * 60)
    print("BLOCKING RESPONSE: The 'Dead Silence' Problem")
    print("=" * 60)

    prompts = [
        {
            "name": "Short response",
            "prompt": "What is streaming in the context of LLMs? Answer in 2 sentences.",
            "max_tokens": 80,
        },
        {
            "name": "Medium response",
            "prompt": "Explain the difference between synchronous and asynchronous programming. Give 3 examples.",
            "max_tokens": 200,
        },
        {
            "name": "Longer response",
            "prompt": "Describe the architecture of a real-time chat application. Cover the backend, frontend, and communication protocol.",
            "max_tokens": 350,
        },
    ]

    results = []

    for test in prompts:
        print(f"\n{'='*60}")
        print(f"TEST: {test['name']}")
        print(f"Prompt: {test['prompt'][:80]}...")
        print("=" * 60)

        print("\n  [Sending request... user sees NOTHING during this wait]\n")

        start = time.perf_counter()

        # --- This is the dead silence zone ---
        # The user stares at a blank screen while this runs.
        result = blocking_generate(
            prompt=test["prompt"],
            max_tokens=test["max_tokens"],
        )

        time_to_first_byte = result["elapsed"]  # Same as total time!
        total_time = result["elapsed"]

        # --- Wall of text appears all at once ---
        print(f"  Response ({len(result['response'])} chars):")
        print(f"  {'-'*50}")
        print(f"  {result['response'][:400]}")
        if len(result["response"]) > 400:
            print(f"  ... ({len(result['response']) - 400} more chars)")
        print(f"  {'-'*50}")

        print(f"\n  Time to first byte : {time_to_first_byte:.3f}s")
        print(f"  Total time         : {total_time:.3f}s")
        print(f"  Tokens generated   : {result['eval_count']}")
        if total_time > 0:
            print(f"  Tokens/sec         : {result['eval_count'] / total_time:.1f}")
        print(f"  Dead silence time  : {time_to_first_byte:.3f}s (100% of total)")

        results.append({
            "name": test["name"],
            "prompt": test["prompt"],
            "response_length": len(result["response"]),
            "time_to_first_byte": round(time_to_first_byte, 4),
            "total_time": round(total_time, 4),
            "tokens_generated": result["eval_count"],
            "dead_silence_pct": 100.0,
        })

    # --- Analysis ---
    print("\n" + "=" * 60)
    print("BLOCKING RESPONSE ANALYSIS")
    print("=" * 60)
    print("""
THE PROBLEM:

    User sends message
         |
         v
    [============ DEAD SILENCE ============]
         |                                 |
    t=0  |  Nothing visible to user        | t=total
         |                                 |
         v                                 v
    Request sent                     Full response appears

Key observations:

1. TIME TO FIRST BYTE = TOTAL TIME
   The user sees nothing until everything is ready.
   There is no partial feedback at all.

2. LONGER RESPONSES = LONGER SILENCE
   A 350-token response means ~10s of staring at nothing.
   The user has no idea if the system is working or broken.

3. USER PERCEPTION
   Studies show that after 1 second of no feedback, users
   start wondering if something is wrong. After 3 seconds,
   they assume it is broken. Blocking calls routinely exceed
   both thresholds.

THE FIX: Streaming (see streaming_response.py)

   With streaming, the first token arrives in ~0.1s.
   Total time stays the same, but the USER EXPERIENCE
   is completely different because they see activity immediately.

--> Next: Run streaming_response.py to see the difference.
""")

    # Save results
    results_path = Path(__file__).parent / "results" / "blocking_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")

    return results


if __name__ == "__main__":
    demonstrate_blocking_response()
