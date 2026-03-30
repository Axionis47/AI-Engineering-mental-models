# Tool Schema Design Patterns

> **Key Insight**: Tool schemas are a contract between you and the LLM. The clearer the contract, the more reliable the behavior.

## The Story So Far

You've learned:
- **Module 1**: Tools ground LLM responses in real data
- **This Module**: How you design tools determines if they work

Bad tools lead to chaos. Good tools lead to reliability.

---

## Run It Yourself

```bash
cd phase-03-tool-use/02-tool-design
Ollama running at OLLAMA_HOST (default http://localhost:11434)

python3 bad_tools.py    # See the anti-patterns
python3 good_tools.py   # See the solutions
```

---

## Anti-Patterns vs Patterns

### 1. Tool Description

❌ **Bad: Vague**
```json
{
  "name": "do_math",
  "description": "Does math stuff"
}
```

✅ **Good: Specific and Actionable**
```json
{
  "name": "calculate",
  "description": "Performs mathematical calculations including arithmetic, percentages, and common functions.\n\nSupported operations:\n- Basic arithmetic: +, -, *, /\n- Percentages: Use '0.15 * 230' for 15% of 230\n- Powers: Use ** (e.g., '2**10')\n- Square root: sqrt(x)\n\nReturns the numerical result."
}
```

### 2. Parameter Names

❌ **Bad: Cryptic**
```json
{
  "q": {
    "type": "string",
    "description": "q"
  }
}
```

✅ **Good: Self-Documenting**
```json
{
  "query": {
    "type": "string",
    "description": "Search query. Be specific for better results. Examples: 'Python list comprehension tutorial'"
  }
}
```

### 3. Type Definitions

❌ **Bad: Wrong Types**
```json
{
  "value": {
    "type": "string",
    "description": "Value"
  }
}
```

✅ **Good: Proper Types with Constraints**
```json
{
  "value": {
    "type": "number",
    "description": "The numeric value to convert. Must be a number."
  },
  "units": {
    "type": "string",
    "enum": ["kilometers", "miles", "meters", "feet"],
    "description": "The unit to convert from."
  }
}
```

### 4. Required Fields

❌ **Bad: Missing Requirements**
```json
{
  "required": ["value"]
}
// But conversion needs from_unit and to_unit too!
```

✅ **Good: All Necessary Fields Required**
```json
{
  "required": ["value", "from_unit", "to_unit"]
}
```

---

## The Complete Good Tool Template

```json
{
  "name": "tool_name_verb_noun",
  "description": "One sentence: what this tool does and when to use it.\n\nCapabilities:\n- Bullet point 1\n- Bullet point 2\n\nReturns: What the tool returns.\n\nNotes: Any important caveats or usage notes.",
  "input_schema": {
    "type": "object",
    "properties": {
      "main_param": {
        "type": "string|number|boolean|array|object",
        "description": "What this parameter is. Examples: 'example1', 'example2'"
      },
      "option_param": {
        "type": "string",
        "enum": ["option1", "option2", "option3"],
        "description": "When to use each option. Defaults to 'option1'."
      },
      "numeric_param": {
        "type": "integer",
        "description": "What this number represents.",
        "minimum": 1,
        "maximum": 100
      }
    },
    "required": ["main_param"]
  }
}
```

---

## Tool Naming Conventions

| Pattern | Example | When to Use |
|---------|---------|-------------|
| `verb_noun` | `get_weather` | Retrieve data |
| `action_target` | `send_email` | Perform action |
| `calculate_X` | `calculate_tax` | Computation |
| `convert_X` | `convert_units` | Transformation |
| `search_X` | `search_web` | Discovery |
| `create_X` | `create_document` | Generation |

---

## Description Best Practices

### Include These Elements:

1. **What it does** (first sentence)
2. **When to use it** (use cases)
3. **What it supports** (capabilities list)
4. **What it returns** (output format)
5. **Important caveats** (side effects, limitations)

### Example:

```
Sends an email to the specified recipient.

Use this when the user explicitly asks to send an email.

IMPORTANT: This action cannot be undone. Always confirm with the user before sending.

Returns a confirmation with message ID on success, or error details on failure.
```

---

## Parameter Design Checklist

- [ ] Name is self-explanatory (no `q`, `x`, `val`)
- [ ] Type matches the actual data (`number` not `string` for numeric values)
- [ ] Description includes example values
- [ ] Enum used for limited valid options
- [ ] Min/max constraints for numeric ranges
- [ ] Required array includes all necessary fields
- [ ] Optional parameters have sensible defaults documented

---

## Common Mistakes and Fixes

| Mistake | Problem | Fix |
|---------|---------|-----|
| Overlapping tools | Model picks randomly | Merge or clearly differentiate |
| Generic names | Ambiguous purpose | Use specific verb_noun |
| Missing examples | Format guessing | Add 2-3 examples |
| String for numbers | Type errors | Use proper JSON types |
| Vague "input" | Unknown format | Name specifically |
| No constraints | Invalid values | Add enum/min/max |

---

## Real-World Example: Weather Tool

### Before (Bad)
```json
{
  "name": "weather",
  "description": "Gets weather",
  "input_schema": {
    "type": "object",
    "properties": {
      "loc": {"type": "string"}
    }
  }
}
```

### After (Good)
```json
{
  "name": "get_current_weather",
  "description": "Retrieves current weather conditions for a specific city. Returns temperature, conditions (sunny, cloudy, rainy, etc.), humidity, and wind speed. Use this when the user asks about current weather, not forecasts.",
  "input_schema": {
    "type": "object",
    "properties": {
      "city": {
        "type": "string",
        "description": "City name, optionally with country. Examples: 'Paris', 'New York', 'Tokyo, Japan'"
      },
      "units": {
        "type": "string",
        "enum": ["metric", "imperial"],
        "description": "Unit system for temperature and wind. 'metric' = Celsius/km/h, 'imperial' = Fahrenheit/mph. Defaults to 'metric'."
      }
    },
    "required": ["city"]
  }
}
```

---

## Bridge to Next Module

Good tool design prevents many errors. But some errors are inevitable:
- Network failures
- Rate limits
- Invalid external data
- Timeout issues

Module 3 covers how to handle these gracefully.

→ Continue to `../03-error-handling/`

---

> "A well-designed tool schema is worth a thousand retry attempts."
