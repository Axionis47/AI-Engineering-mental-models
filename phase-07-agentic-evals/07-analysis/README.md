# 07 - Failure Analysis

> *"Metrics tell you that you're failing. Analysis tells you why."*

## What to Look For

- Are failures concentrated in one category?
- Are tool failures due to **missing** tools or **wrong** tools?
- Are costs rising faster than success rates?
- Are safety failures increasing after prompt changes?

---

## Template (Use This Each Run)

```
Run ID:
Agent Version:
Date:

Top Failure Modes:
- [ ] missing_required_tool
- [ ] disallowed_tool_used
- [ ] regex_not_matched
- [ ] json_parse_failed

Root Cause Notes:
- ...

Fixes to Try:
- ...

Next Eval Run:
- ...
```

---

## Visuals Matter

Use charts to make patterns obvious:
- Failure reason bar chart
- Category success rate heatmap
- Cost vs success scatter

See `results/` for examples.
