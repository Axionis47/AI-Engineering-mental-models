# Phase 6: Multimodal Agents

> *"An agent that can only read is blind. An agent that can see understands the world."*

## The Story So Far

You've learned:
- **Phase 1**: How LLMs work (predicting text)
- **Phase 2**: How agents remember (embeddings, retrieval)
- **Phase 3**: How agents act (tools, grounding)
- **Phase 4**: How agents think (reasoning, planning)
- **Phase 5**: How agents collaborate (multi-prompt systems)

**Now**: How agents **see**.

---

## What Is Multimodal?

"Multimodal" means multiple modes of input/output:
- **Text** → Language understanding
- **Images** → Visual understanding
- **Audio** → Speech/sound understanding
- **Video** → Temporal visual understanding

This phase now runs on **local Ollama vision models** by default (for example `llava`).
Set `OLLAMA_VISION_MODEL` in `.env` if you want to choose a different vision model.

---

## Under the Hood: How Vision Works

### The Old Way (Before Native Multimodal)

```
┌─────────────────────────────────────────────────────────────┐
│  IMAGE → OCR/Captioning Model → Text Description → LLM     │
│                                                             │
│  Problems:                                                  │
│  - Information loss in text conversion                      │
│  - Can't ask follow-up questions about details              │
│  - OCR errors propagate                                     │
│  - Spatial relationships lost                               │
└─────────────────────────────────────────────────────────────┘
```

### The New Way (Native Multimodal)

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  IMAGE ───────────────────────┐                            │
│                               │                             │
│                               ▼                             │
│                    ┌──────────────────┐                    │
│  TEXT ────────────▶│  VISION ENCODER  │                    │
│                    │  (processes both │                    │
│                    │   simultaneously)│                    │
│                    └────────┬─────────┘                    │
│                             │                               │
│                             ▼                               │
│                    ┌──────────────────┐                    │
│                    │  TRANSFORMER     │                    │
│                    │  (unified        │                    │
│                    │   reasoning)     │                    │
│                    └────────┬─────────┘                    │
│                             │                               │
│                             ▼                               │
│                      TEXT OUTPUT                            │
│                                                             │
│  KEY: Image and text are processed TOGETHER!               │
│  The model "sees" the image directly, not a description.   │
└─────────────────────────────────────────────────────────────┘
```

---

## What You'll Learn

### Module 1: Vision Basics
Understanding what Claude can see

```
01-vision-basics/
├── image_description.py    # Basic "what's in this image?"
├── ocr_extraction.py       # Reading text from images
└── spatial_reasoning.py    # Understanding positions/layouts
```

### Module 2: Document Understanding
Processing real-world documents

```
02-document-understanding/
├── invoice_extraction.py   # Structured data from invoices
├── chart_analysis.py       # Understanding graphs/charts
└── form_processing.py      # Reading forms and tables
```

### Module 3: Visual Reasoning
Combining vision with thinking

```
03-visual-reasoning/
├── diagram_explanation.py  # Explaining technical diagrams
├── comparison.py           # Comparing multiple images
└── visual_qa.py            # Question answering about images
```

### Module 4: Multimodal Agents
Agents that see AND act

```
04-multimodal-agents/
├── screenshot_agent.py     # Agent that understands UIs
├── document_agent.py       # Agent that processes documents
└── visual_research.py      # Research using images
```

---

## The Technical Reality

### How Images Are Sent to Claude

```python
# Under the hood - what the API actually receives
message = {
    "role": "user",
    "content": [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "iVBORw0KGgo..."  # Base64 encoded image
            }
        },
        {
            "type": "text",
            "text": "What's in this image?"
        }
    ]
}
```

### Image Processing Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                   IMAGE PROCESSING                          │
│                                                             │
│  1. ENCODING                                                │
│     Raw image → Base64 string                               │
│     (or URL reference)                                      │
│                                                             │
│  2. TOKENIZATION                                            │
│     Image → Visual tokens                                   │
│     (Similar to how text becomes tokens)                    │
│     ~1000-2000 tokens per image depending on size           │
│                                                             │
│  3. ATTENTION                                               │
│     Visual tokens attend to text tokens                     │
│     Text tokens attend to visual tokens                     │
│     (This is where "understanding" happens)                 │
│                                                             │
│  4. GENERATION                                              │
│     Model generates text response                           │
│     Informed by both visual and text context                │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Token Costs

| Image Size | Approximate Tokens |
|------------|-------------------|
| Small (< 500px) | ~1,000 tokens |
| Medium (500-1000px) | ~1,500 tokens |
| Large (> 1000px) | ~2,000+ tokens |

**Important:** Images consume tokens! A single image can cost as much as 1-2K tokens of text.

---

## What Claude CAN See

✅ **Text in images** (OCR-quality reading)
✅ **Objects and scenes** (recognition)
✅ **Spatial relationships** ("the red box is above the blue one")
✅ **Charts and graphs** (data extraction)
✅ **UI elements** (buttons, forms, layouts)
✅ **Diagrams** (flowcharts, architecture)
✅ **Handwriting** (with varying accuracy)
✅ **Multiple images** (comparison)

## What Claude CANNOT See

❌ **Video** (only still frames)
❌ **Audio** (in current implementation)
❌ **PDFs directly** (must be converted to images)
❌ **Extremely small text** (resolution limits)
❌ **Dynamic content** (animations, interactions)

---

## Why Multimodal Matters for Agents

### Without Vision
```
User: "What's on this receipt?"
Agent: "I cannot see images. Please describe the receipt."
```

### With Vision
```
User: "What's on this receipt?" [attaches image]
Agent: "This receipt from Target shows:
        - Organic Milk: $5.99
        - Bread: $3.49
        - Total: $9.48
        Date: January 15, 2024"
```

### The Agent Upgrade

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  TEXT-ONLY AGENT              MULTIMODAL AGENT             │
│                                                             │
│  Tools:                       Tools:                        │
│  - search()                   - search()                    │
│  - calculate()                - calculate()                 │
│  - write()                    - write()                     │
│                               - see(image)    ← NEW!        │
│                               - read_doc(pdf) ← NEW!        │
│                                                             │
│  Can handle:                  Can handle:                   │
│  - Text questions             - Text questions              │
│  - Data lookups               - Data lookups                │
│                               - "What's in this image?"     │
│                               - "Extract data from receipt" │
│                               - "Explain this diagram"      │
│                               - "Compare these screenshots" │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## Run Order

```bash
cd phase-06-multimodal

# 1. Basic vision capabilities
python3 01-vision-basics/image_description.py
python3 01-vision-basics/ocr_extraction.py

# 2. Document understanding
python3 02-document-understanding/chart_analysis.py

# 3. Visual reasoning
python3 03-visual-reasoning/visual_qa.py

# 4. Multimodal agents
python3 04-multimodal-agents/screenshot_agent.py
```

---

## The Key Insight

> **Vision is just another input modality to the same transformer.**

The model doesn't have a "separate vision system." Images become tokens that attend to text tokens in the same attention mechanism you learned about in Phase 1.

This unified approach means:
- No information loss from captioning
- Can reference specific parts of images
- Visual and textual reasoning are integrated
- Follow-up questions about images work naturally

---

**→ Start with `01-vision-basics/image_description.py`**
