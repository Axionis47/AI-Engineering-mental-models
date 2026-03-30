"""
Streaming LLM Response: Tokens as They Arrive

WHY THIS EXISTS:
Streaming is the fix for the "dead silence" problem shown in
blocking_response.py. Instead of waiting for the entire response,
we receive and display each token the moment it is generated.

THE SOLUTION:
Call Ollama with stream=True. The response is a stream of JSON lines,
each containing a "response" field with one or a few tokens. We print
each token immediately with flush=True so the user sees it right away.

RUN THIS:
    python streaming_response.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Tokens appear one by one as they are generated
- Time-to-first-token is ~0.1s (vs 3-5s for blocking)
- Total time is roughly the same as blocking
- The user experience is dramatically better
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

from stream_utils import stream_generate_timed, blocking_generate


def demonstrate_streaming_response():
    """Show the time-to-first-token improvement with streaming."""
    print("=" * 60)
    print("STREAMING RESPONSE: Tokens as They Arrive")
    print("=" * 60)

    prompt = (
        "Explain why streaming improves user experience in AI applications. "
        "Give 3 specific reasons with examples."
    )
    max_tokens = 250

    # --- Part 1: Blocking call for comparison ---
    print("\n--- BLOCKING (for comparison) ---")
    print("  [Waiting in silence...]\n")

    blocking_result = blocking_generate(prompt=prompt, max_tokens=max_tokens)
    blocking_ttfb = blocking_result["elapsed"]
    blocking_total = blocking_result["elapsed"]

    print(f"  Response: {blocking_result['response'][:200]}...")
    print(f"\n  Time to first byte : {blocking_ttfb:.3f}s")
    print(f"  Total time         : {blocking_total:.3f}s")
    print(f"  Dead silence       : {blocking_ttfb:.3f}s")

    # --- Part 2: Streaming call ---
    print(f"\n{'='*60}")
    print("--- STREAMING ---")
    print("  [Watch tokens appear in real time]\n")

    start = time.perf_counter()
    first_token_time = None
    token_count = 0
    full_response = []
    token_times = []

    for chunk in stream_generate_timed(prompt=prompt, max_tokens=max_tokens):
        token = chunk["token"]
        elapsed = chunk["time"]

        if first_token_time is None:
            first_token_time = elapsed

        # Print each token as it arrives -- this is the key!
        print(token, end="", flush=True)

        full_response.append(token)
        token_times.append(elapsed)
        token_count += 1

    total_time = time.perf_counter() - start

    if first_token_time is None:
        first_token_time = total_time

    # --- Part 3: Comparison ---
    print(f"\n\n{'='*60}")
    print("STREAMING vs BLOCKING COMPARISON")
    print("=" * 60)

    print(f"""
    Metric                   Blocking        Streaming
    --------------------------------------------------------
    Time to first token:     {blocking_ttfb:>8.3f}s       {first_token_time:>8.3f}s
    Total time:              {blocking_total:>8.3f}s       {total_time:>8.3f}s
    Dead silence:            {blocking_ttfb:>8.3f}s       {first_token_time:>8.3f}s
    Tokens generated:        {blocking_result['eval_count']:>8d}        {token_count:>8d}

    TTFT improvement:        {blocking_ttfb / max(first_token_time, 0.001):>8.1f}x faster first token
    """)

    # Token arrival timeline
    print("  Token arrival timeline (first 20 tokens):")
    print("  " + "-" * 50)
    for i, t in enumerate(token_times[:20]):
        bar_len = int(t / max(total_time, 0.001) * 40)
        bar = "#" * bar_len
        print(f"  Token {i+1:>3d}: {t:>6.3f}s |{bar}")
    if len(token_times) > 20:
        print(f"  ... ({len(token_times) - 20} more tokens)")

    # --- Analysis ---
    print(f"\n{'='*60}")
    print("WHY STREAMING MATTERS")
    print("=" * 60)
    print("""
THE KEY INSIGHT:

    Total generation time is roughly the SAME for both approaches.
    The model generates tokens at the same speed either way.

    But the USER EXPERIENCE is completely different:

    Blocking:
    t=0                                          t=5s
    |.................. nothing ...................|FULL TEXT|

    Streaming:
    t=0    t=0.1s                                 t=5s
    |......|tok1|tok2|tok3|...|...|...|...|...|...|done|

    The first token arrives in ~0.1s instead of ~5s.
    The user sees activity immediately.
    They KNOW the system is working.

IMPLEMENTATION:

    The Ollama API with stream=True returns one JSON object
    per line. Each object has a "response" field containing
    one or a few tokens, and a "done" field indicating
    whether generation is complete.

    We read these line by line and print each token with
    flush=True so it appears immediately in the terminal.

--> Next: Run streaming_tools.py to see streaming with tool calls.
""")

    # Save results
    results_path = Path(__file__).parent / "results" / "streaming_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    comparison = {
        "prompt": prompt,
        "blocking": {
            "time_to_first_byte": round(blocking_ttfb, 4),
            "total_time": round(blocking_total, 4),
            "tokens": blocking_result["eval_count"],
        },
        "streaming": {
            "time_to_first_token": round(first_token_time, 4),
            "total_time": round(total_time, 4),
            "tokens": token_count,
            "first_20_token_times": [round(t, 4) for t in token_times[:20]],
        },
        "ttft_improvement_factor": round(
            blocking_ttfb / max(first_token_time, 0.001), 2
        ),
    }
    with open(results_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"Results saved to {results_path}")

    return comparison


if __name__ == "__main__":
    demonstrate_streaming_response()
