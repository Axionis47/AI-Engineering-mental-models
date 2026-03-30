"""
Image Description: Basic Vision Capabilities

WHY THIS EXISTS:
This demonstrates Claude's native vision capabilities.
We'll see exactly how images are processed and what the model "sees."

UNDER THE HOOD:
Images are converted to base64, sent as part of the message,
and processed by a vision encoder that creates visual tokens.
These visual tokens attend to text tokens in the transformer.

RUN THIS:
    python3 image_description.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)
    pip install Pillow

OBSERVE:
- How images are encoded and sent
- What details the model picks up
- Token costs of vision
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import os
import base64
from dotenv import load_dotenv
import json
from pathlib import Path
from io import BytesIO

# PIL for creating actual PNG images (Claude doesn't support SVG)
from PIL import Image, ImageDraw, ImageFont

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

def create_test_image_png() -> str:
    """
    Create a simple test PNG image with shapes and return its base64 encoding.

    UNDER THE HOOD:
    We use PIL to create actual PNG images because Claude's API only accepts:
    - image/jpeg
    - image/png
    - image/gif
    - image/webp

    SVG is NOT supported - it's vector format, not raster.
    """
    # Create a 400x300 image with light gray background
    img = Image.new('RGB', (400, 300), color='#f0f0f0')
    draw = ImageDraw.Draw(img)

    # Red rectangle (top-left area)
    draw.rectangle([50, 50, 150, 130], fill='#e74c3c', outline='#c0392b', width=2)

    # Blue circle (top-right area)
    draw.ellipse([230, 40, 330, 140], fill='#3498db', outline='#2980b9', width=2)

    # Green triangle (bottom-center)
    draw.polygon([(200, 250), (150, 180), (250, 180)], fill='#2ecc71', outline='#27ae60')

    # Add text labels (using default font)
    draw.text((70, 135), "Rectangle", fill='#333333')
    draw.text((255, 145), "Circle", fill='#333333')
    draw.text((175, 255), "Triangle", fill='#333333')

    # Title
    draw.text((120, 10), "Basic Shapes Test Image", fill='#333333')

    # Convert to base64
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return base64.standard_b64encode(buffer.getvalue()).decode('utf-8')


def create_chart_png() -> str:
    """
    Create a simple bar chart PNG image.

    UNDER THE HOOD:
    The chart shows Q1-Q4 sales data. Claude will:
    1. See the visual representation of bars
    2. Read the text labels
    3. Understand the relationship between bar heights and values
    """
    # Create a 400x300 image with white background
    img = Image.new('RGB', (400, 300), color='white')
    draw = ImageDraw.Draw(img)

    # Title
    draw.text((130, 10), "Quarterly Sales (2024)", fill='#333333')

    # Y-axis
    draw.line([(50, 50), (50, 250)], fill='#333333', width=2)

    # X-axis
    draw.line([(50, 250), (370, 250)], fill='#333333', width=2)

    # Bar data: (x_start, height, value_label)
    bars = [
        (70, 100, "$50K", "Q1"),   # Height 100 = $50K
        (150, 150, "$75K", "Q2"),  # Height 150 = $75K
        (230, 170, "$85K", "Q3"),  # Height 170 = $85K
        (310, 130, "$65K", "Q4"),  # Height 130 = $65K
    ]

    for x, height, value, quarter in bars:
        # Draw bar (from bottom up)
        y_top = 250 - height
        draw.rectangle([x, y_top, x + 50, 250], fill='#3498db')

        # Value label on bar
        draw.text((x + 10, y_top + 5), value, fill='white')

        # Quarter label below bar
        draw.text((x + 15, 255), quarter, fill='#333333')

    # Y-axis labels
    draw.text((20, 245), "$0", fill='#333333')
    draw.text((15, 145), "$50K", fill='#333333')
    draw.text((10, 45), "$100K", fill='#333333')

    # Convert to base64
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return base64.standard_b64encode(buffer.getvalue()).decode('utf-8')


def analyze_image(client: OllamaClient, image_base64: str, prompt: str) -> dict:
    """
    Send an image to Claude for analysis.

    UNDER THE HOOD:
    1. Image is base64 encoded (PNG format)
    2. Sent as part of a multi-part message
    3. Vision encoder converts to visual tokens
    4. Visual tokens join text tokens in attention
    5. Model generates response based on both
    """

    print("\n" + "="*60)
    print("UNDER THE HOOD: Image Processing")
    print("="*60)

    # Calculate approximate image size
    image_size_kb = len(image_base64) * 3 / 4 / 1024  # base64 is ~33% larger

    print(f"""
    ┌─────────────────────────────────────────────────────────┐
    │                   API MESSAGE STRUCTURE                 │
    │                                                         │
    │  {{                                                      │
    │    "role": "user",                                      │
    │    "content": [                                         │
    │      {{                                                  │
    │        "type": "image",                                 │
    │        "source": {{                                      │
    │          "type": "base64",                              │
    │          "media_type": "image/png",                     │
    │          "data": "<{len(image_base64)} chars>"          │
    │        }}                                                │
    │      }},                                                 │
    │      {{                                                  │
    │        "type": "text",                                  │
    │        "text": "{prompt[:50]}..."                       │
    │      }}                                                  │
    │    ]                                                    │
    │  }}                                                      │
    │                                                         │
    │  IMAGE DETAILS:                                         │
    │  - Format: PNG (raster, not vector)                    │
    │  - Base64 size: {len(image_base64):,} chars                    │
    │  - Approx image size: {image_size_kb:.1f} KB                     │
    │                                                         │
    │  PROCESSING PIPELINE:                                   │
    │  1. Base64 → Decoded PNG bytes                         │
    │  2. PNG → Pixel array (400x300 = 120,000 pixels)      │
    │  3. Pixels → Visual tokens (~1000-2000 tokens)        │
    │  4. Text prompt → Text tokens                          │
    │  5. [Visual + Text] → Cross-attention                 │
    │  6. Transformer → Text output                          │
    └─────────────────────────────────────────────────────────┘
    """)

    message = {
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",  # Must be png, jpeg, gif, or webp
                    "data": image_base64
                }
            },
            {
                "type": "text",
                "text": prompt
            }
        ]
    }

    print("Sending PNG image to Claude...")

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        messages=[message]
    )

    return {
        "prompt": prompt,
        "response": response.content[0].text,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "image_size_bytes": len(image_base64),
        "image_format": "PNG"
    }


def demonstrate_vision_basics():
    """Demonstrate basic vision capabilities."""

    print("="*60)
    print("VISION BASICS: What Claude Can See")
    print("="*60)

    client = get_client()
    results = []

    # Test 1: Basic shape recognition
    print("\n" + "="*60)
    print("TEST 1: Shape Recognition")
    print("="*60)

    print("\n🎨 Creating test image with PIL (400x300 PNG)...")
    shapes_png = create_test_image_png()
    print(f"   Generated {len(shapes_png):,} base64 characters")

    result1 = analyze_image(
        client,
        shapes_png,
        "Describe what you see in this image. List all shapes, their colors, and their positions relative to each other."
    )
    results.append({"test": "shape_recognition", **result1})

    print(f"\n📷 Image: Basic shapes (PNG)")
    print(f"📊 Tokens used: {result1['input_tokens']} input, {result1['output_tokens']} output")
    print(f"\n🤖 Claude's response:")
    print("-" * 40)
    print(result1['response'])

    # Test 2: Chart reading
    print("\n" + "="*60)
    print("TEST 2: Chart Understanding")
    print("="*60)

    print("\n📊 Creating bar chart image with PIL (400x300 PNG)...")
    chart_png = create_chart_png()
    print(f"   Generated {len(chart_png):,} base64 characters")

    result2 = analyze_image(
        client,
        chart_png,
        "This is a bar chart. Extract all the data: What are the labels? What are the values? What is the trend?"
    )
    results.append({"test": "chart_reading", **result2})

    print(f"\n📷 Image: Bar chart (PNG)")
    print(f"📊 Tokens used: {result2['input_tokens']} input, {result2['output_tokens']} output")
    print(f"\n🤖 Claude's response:")
    print("-" * 40)
    print(result2['response'])

    # Test 3: Spatial reasoning
    print("\n" + "="*60)
    print("TEST 3: Spatial Reasoning")
    print("="*60)

    result3 = analyze_image(
        client,
        shapes_png,  # Reuse the same shapes image
        "Answer these spatial questions:\n1. Which shape is on the left side?\n2. Which shape is at the bottom?\n3. What color is the shape in the top-right area?"
    )
    results.append({"test": "spatial_reasoning", **result3})

    print(f"\n📷 Image: Same shapes image (reused)")
    print(f"📊 Tokens used: {result3['input_tokens']} input, {result3['output_tokens']} output")
    print(f"\n🤖 Claude's response:")
    print("-" * 40)
    print(result3['response'])

    # Summary
    print("\n" + "="*60)
    print("VISION CAPABILITIES: Summary")
    print("="*60)

    total_input = sum(r['input_tokens'] for r in results)
    total_output = sum(r['output_tokens'] for r in results)

    print(f"""
TESTS COMPLETED: 3

TOKEN USAGE:
- Total input tokens: {total_input}
- Total output tokens: {total_output}
- Note: Images add ~1000-2000 tokens each!

WHAT CLAUDE CAN SEE:

1. SHAPES AND OBJECTS
   ✅ Recognizes geometric shapes
   ✅ Identifies colors accurately
   ✅ Reads text labels in images

2. DATA VISUALIZATION
   ✅ Understands chart types (bar, line, pie, etc.)
   ✅ Extracts numerical values
   ✅ Identifies trends and patterns

3. SPATIAL RELATIONSHIPS
   ✅ Left/right positioning
   ✅ Top/bottom positioning
   ✅ Relative positions between objects

UNDER THE HOOD - How It Works:

┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  IMAGE INPUT                                                │
│      │                                                      │
│      ▼                                                      │
│  ┌─────────────────┐                                       │
│  │  VISION ENCODER │                                       │
│  │  (ViT-style)    │                                       │
│  │                 │                                       │
│  │  Splits image   │                                       │
│  │  into patches   │                                       │
│  │  (16x16 pixels) │                                       │
│  │                 │                                       │
│  │  Each patch →   │                                       │
│  │  embedding      │                                       │
│  └────────┬────────┘                                       │
│           │                                                 │
│           ▼                                                 │
│  ┌─────────────────┐                                       │
│  │ VISUAL TOKENS   │ (~1000-2000 tokens per image)        │
│  └────────┬────────┘                                       │
│           │                                                 │
│           ├──────────────────┐                             │
│           │                  │                             │
│           ▼                  ▼                             │
│  ┌─────────────────┐  ┌─────────────────┐                 │
│  │ TEXT TOKENS     │  │ CROSS-ATTENTION │                 │
│  │ (your prompt)   │◄─┤ (visual ↔ text) │                 │
│  └────────┬────────┘  └─────────────────┘                 │
│           │                                                 │
│           ▼                                                 │
│  ┌─────────────────┐                                       │
│  │ TRANSFORMER     │                                       │
│  │ (same as text!) │                                       │
│  └────────┬────────┘                                       │
│           │                                                 │
│           ▼                                                 │
│     TEXT OUTPUT                                            │
│                                                             │
│  KEY INSIGHT: Vision is "just" more tokens in the same    │
│  transformer architecture. That's why it works so well!   │
└─────────────────────────────────────────────────────────────┘

→ Next: See ocr_extraction.py for text-from-image capabilities
""")

    # Save results
    with open("results/vision_basics_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/vision_basics_results.json")

    return results


if __name__ == "__main__":
    demonstrate_vision_basics()