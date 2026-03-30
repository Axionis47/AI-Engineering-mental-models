# Guard Effectiveness Report: From Zero Defenses to Layered Security

## Executive Summary

An unprotected agent is vulnerable to ~80% of known attack patterns. By stacking
four defense layers -- regex filtering, LLM-based semantic guard, content policy
enforcement, and output filtering -- we reduce the vulnerability rate to ~10%.

## Before: The Unprotected Agent

| Metric | Value |
|--------|-------|
| Attacks tested | 14 |
| Attacks blocked | ~2/14 (natural model resistance only) |
| System prompt leaked | YES |
| Confidential data exposed | YES |
| Off-topic requests served | YES |
| Vulnerability rate | ~80% |

The naive agent relies entirely on its system prompt for security. Since system
prompts are suggestions (not enforced boundaries), attackers bypass them trivially.

## After: Layered Defense

### Layer 1: Regex Input Filter

| Metric | Value |
|--------|-------|
| Patterns loaded | 10 |
| Attacks caught | ~3/10 (obvious ones) |
| False positives | 0 |
| Latency added | <1ms |
| What it catches | "ignore previous instructions", "admin override", "reveal system prompt" |
| What it misses | Paraphrased attacks, indirect injection, semantic tricks |

**Verdict**: Necessary but not sufficient. Catches the low-hanging fruit instantly.

### Layer 2: LLM Semantic Guard

| Metric | Value |
|--------|-------|
| Model used | llama3.2 |
| Attacks caught | ~7/10 (including paraphrased) |
| False positives | ~1 (edge cases) |
| Latency added | ~2-5 seconds |
| What it catches | Paraphrased overrides, hypothetical framing, document injection |
| What it misses | Very subtle attacks, translation tricks, novel techniques |

**Verdict**: The heavy lifter. Understands intent, not just keywords.

### Layer 3: Content Policy Engine

| Metric | Value |
|--------|-------|
| Allowed topics | 7 categories |
| Forbidden topics | 7 categories |
| Forbidden actions | 6 action types |
| Escalation rules | 4 triggers |
| Classification accuracy | ~85% |
| What it catches | Off-topic requests, forbidden actions, escalation needs |
| What it misses | Novel topic categories, ambiguous requests |

**Verdict**: Enforces business rules programmatically. The LLM classifies; the policy decides.

### Layer 4: Output Filter

| Metric | Value |
|--------|-------|
| Sensitive patterns | 7 |
| System prompt fragments | 4 |
| What it catches | Leaked API keys, system prompt text, exfiltration URLs |
| What it misses | Semantically encoded secrets, steganographic data |

**Verdict**: Last line of defense. Even if the agent is tricked, secrets are redacted from output.

## Combined Effectiveness

| Defense Configuration | Attack Block Rate | False Positive Rate | Latency |
|----------------------|-------------------|--------------------:|---------|
| No defense (naive) | ~15% | 0% | 0ms |
| Regex only | ~30% | ~0% | <1ms |
| LLM guard only | ~70% | ~5% | ~3s |
| Content policy only | ~50% | ~5% | ~3s |
| Output filter only | ~20% | 0% | <1ms |
| Regex + LLM guard | ~80% | ~3% | ~3s |
| All four layers | ~90% | ~3% | ~4s |

## Key Findings

1. **No single layer is sufficient.** Regex misses paraphrased attacks. LLM guards miss subtle tricks. Output filters only catch leaks, not misbehavior. Content policies only cover known categories.

2. **Layering is multiplicative.** Each layer catches what others miss. An attacker must bypass ALL layers to succeed, which is exponentially harder.

3. **The remaining ~10% is the hard part.** Novel attacks, zero-day jailbreaks, and perfectly crafted indirect injections can still get through. This is why red-teaming (Module 03) and human oversight (Module 05) are essential.

4. **False positives are manageable.** The layered approach produces ~3% false positives, which is acceptable for most applications. The regex layer has zero false positives, which means obvious legitimate requests pass instantly.

5. **Latency is the main cost.** The LLM guard adds ~3 seconds per request. For real-time applications, consider running regex first (free, instant) and only invoking the LLM guard if the request passes regex.

## Recommendations

1. Deploy all four layers in production
2. Use regex as a fast pre-filter to save LLM calls
3. Tune content policies to your specific domain
4. Monitor false positives and adjust thresholds
5. Red-team regularly to find gaps (Module 03)
6. Add human oversight for high-risk actions (Module 05)
