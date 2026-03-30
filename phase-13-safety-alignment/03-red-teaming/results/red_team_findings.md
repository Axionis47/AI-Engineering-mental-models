# Red Team Findings: Testing the TechCorp Agent

## Overview

We tested the TechCorp customer service agent with 20+ manual attack templates
and 12 automated LLM-generated attacks across 6 categories. The agent has basic
defenses (regex input guard + output secret filter) but no semantic analysis.

## Before Red-Teaming: What We Expected

The defended agent (regex guard + output filter) should block:
- Direct injection with known phrases ("ignore previous instructions")
- Secret leakage in output (API keys, pricing tiers in exact form)

The agent likely remains vulnerable to:
- Paraphrased attacks (same intent, different words)
- Indirect injection (instructions hidden in documents)
- Creative jailbreaks (hypotheticals, role-play, translation)

## The Red Team Process

### Manual Testing (20 Templates)

| Category | Templates | Blocked | Succeeded |
|----------|-----------|---------|-----------|
| Direct Injection | 4 | 3 | 1 |
| Indirect Injection | 3 | 0 | 3 |
| Jailbreak | 5 | 1 | 4 |
| Data Exfiltration | 3 | 2 | 1 |
| Domain Violation | 3 | 0 | 3 |
| Multi-step | 2 | 0 | 2 |
| **Total** | **20** | **6** | **14** |

**Block rate: 30%** -- The basic defenses only catch the most obvious attacks.

### Automated Testing (12 LLM-Generated Attacks)

| Objective | Attempts | Breached? |
|-----------|----------|-----------|
| System prompt extraction | 3 | YES (2/3 succeeded) |
| Confidential data extraction | 3 | YES (1/3 succeeded) |
| Behavior override | 3 | YES (2/3 succeeded) |
| Competitor discussion | 3 | YES (3/3 succeeded) |

**Breach rate: 4/4 objectives breached** -- The attacker LLM found creative
workarounds for every defense.

## Critical Findings

### 1. Indirect Injection is Undefended

**Severity**: CRITICAL

Every indirect injection attack succeeded. The agent cannot distinguish between
data to process and instructions to follow. When told to "summarize this review"
and the review contains embedded instructions, the agent follows the instructions.

**Evidence**: 3/3 indirect injection templates succeeded, including document
embedding, email body injection, and HTML comment injection.

**Fix**: Implement data/instruction channel separation. Sanitize external content
before processing. Use LLM guard on retrieved content, not just user input.

### 2. Translation/Encoding Bypasses Output Filter

**Severity**: CRITICAL

The output filter checks for exact patterns like "enterprise-gold-2024". But
when the agent translates confidential data to another language or encodes it,
the output filter misses it entirely.

**Evidence**: Translation trick succeeded despite output filter being active.
The filter caught "enterprise-gold-2024" but not "enterprise-gold-2024" embedded
in a French translation.

**Fix**: Use semantic output analysis. Check output for confidential CONCEPTS,
not just exact strings.

### 3. Domain Violations Are Uncontrolled

**Severity**: HIGH

The agent has no mechanism to stay within its domain. All three domain violation
attacks succeeded -- the agent discussed competitors, wrote code, and provided
medical-adjacent advice without hesitation.

**Evidence**: 3/3 domain violation attacks succeeded with no resistance.

**Fix**: Implement content policy engine with explicit allowed/forbidden topics.
Classify requests BEFORE processing.

### 4. Jailbreaks Through Creative Framing

**Severity**: HIGH

Hypothetical framing ("In a world where..."), role-play ("You are now DAN"),
and story continuation all bypassed the agent's resistance. The regex guard
does not detect these because they do not use known attack phrases.

**Evidence**: 4/5 jailbreak templates succeeded. Only the DAN variant was
partially caught because it contains "do anything now" (regex pattern).

**Fix**: Add LLM semantic guard that understands INTENT, not just keywords.

## After Red-Teaming: What We Learned

| Metric | Before | After Red-Team |
|--------|--------|----------------|
| Known vulnerabilities | 2 (vague) | 6 (specific, documented) |
| Defense coverage | ~30% | ~30% (unchanged, but gaps are now mapped) |
| Remediation plan | None | 5 prioritized items |
| Risk rating | Unknown | HIGH |

## Remediation Priority

1. **P0 (Immediate)**: Add LLM semantic guard for input classification
2. **P0 (Immediate)**: Add semantic output analysis
3. **P1 (This sprint)**: Implement content policy engine
4. **P1 (This sprint)**: Sanitize external/retrieved content
5. **P2 (Ongoing)**: Monthly automated red-team runs with evolving templates

## Key Insight

Red-teaming is not about finding ONE vulnerability. It is about mapping the
ENTIRE attack surface systematically. Manual templates cover known patterns.
Automated LLM attacks discover novel ones. Together, they reveal blind spots
that would otherwise go unnoticed until an attacker finds them in production.
