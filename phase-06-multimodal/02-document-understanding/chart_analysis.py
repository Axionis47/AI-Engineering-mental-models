"""
Chart Analysis: Extracting Data from Visualizations

WHY THIS EXISTS:
This demonstrates Claude's ability to understand and extract data
from charts, graphs, and other data visualizations.

UNDER THE HOOD:
The vision encoder processes the chart as visual tokens.
The model has learned patterns for:
- Bar charts, line charts, pie charts
- Axes, labels, legends
- Data point positions → numerical values

RUN THIS:
    python3 chart_analysis.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)
    pip install Pillow

OBSERVE:
- How accurately Claude reads chart values
- Understanding of chart structure
- Extraction of trends and insights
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
from io import BytesIO
from PIL import Image, ImageDraw

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

def create_sales_chart() -> tuple[str, dict]:
    """
    Create a sales bar chart PNG with known values for verification.

    UNDER THE HOOD:
    We create PNG images because Claude only accepts raster formats:
    - image/png, image/jpeg, image/gif, image/webp
    SVG (vector format) is NOT supported by the API.
    """

    # The actual data (for verification)
    actual_data = {
        "title": "Monthly Revenue 2024",
        "data": {
            "Jan": 45000,
            "Feb": 52000,
            "Mar": 48000,
            "Apr": 61000,
            "May": 55000,
            "Jun": 72000
        },
        "unit": "USD"
    }

    # Create image with PIL
    img = Image.new('RGB', (500, 350), color='white')
    draw = ImageDraw.Draw(img)

    # Title
    draw.text((150, 15), "Monthly Revenue 2024", fill='#333333')

    # Y-axis
    draw.line([(60, 50), (60, 280)], fill='#333333', width=2)

    # X-axis
    draw.line([(60, 280), (470, 280)], fill='#333333', width=2)

    # Grid lines
    for y in [230, 180, 130, 80]:
        draw.line([(60, y), (470, y)], fill='#dddddd', width=1)

    # Y-axis labels
    y_labels = [("$0", 280), ("$25K", 230), ("$50K", 180), ("$75K", 130), ("$100K", 80)]
    for label, y in y_labels:
        draw.text((15, y - 5), label, fill='#666666')

    # Bars data: (x, value in thousands, month label)
    bars = [
        (80, 45, "Jan"),
        (145, 52, "Feb"),
        (210, 48, "Mar"),
        (275, 61, "Apr"),
        (340, 55, "May"),
        (405, 72, "Jun"),  # Highest - will be green
    ]

    for x, value, month in bars:
        # Height calculation: value/100 * 2 pixels per thousand
        height = int(value * 2.3)  # Scale factor
        y_top = 280 - height

        # Color: green for highest (Jun), blue for others
        color = '#2ecc71' if value == 72 else '#3498db'
        draw.rectangle([x, y_top, x + 50, 280], fill=color)

        # Month label below bar
        draw.text((x + 15, 290), month, fill='#333333')

        # Value label above bar
        draw.text((x + 10, y_top - 15), f"${value}K", fill='#333333')

    # Legend
    draw.text((180, 325), "Green = Highest month", fill='#666666')

    # Convert to base64
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return base64.standard_b64encode(buffer.getvalue()).decode('utf-8'), actual_data


def create_pie_chart() -> tuple[str, dict]:
    """
    Create a pie chart PNG with known values.

    Note: PIL's pie/arc drawing is limited, so we'll create a simplified
    version with labeled segments.
    """
    import math

    actual_data = {
        "title": "Market Share by Product",
        "data": {
            "Product A": 35,
            "Product B": 25,
            "Product C": 20,
            "Product D": 15,
            "Other": 5
        },
        "unit": "percent"
    }

    # Create image
    img = Image.new('RGB', (450, 350), color='white')
    draw = ImageDraw.Draw(img)

    # Title
    draw.text((130, 15), "Market Share by Product", fill='#333333')

    # Pie chart center and radius
    cx, cy, r = 150, 180, 80

    # Colors for each segment
    colors = ['#3498db', '#2ecc71', '#e67e22', '#e74c3c', '#95a5a6']
    segments = list(actual_data["data"].items())

    # Draw pie segments
    start_angle = 0
    for i, (name, percent) in enumerate(segments):
        end_angle = start_angle + (percent / 100) * 360
        draw.pieslice(
            [cx - r, cy - r, cx + r, cy + r],
            start=start_angle,
            end=end_angle,
            fill=colors[i]
        )
        start_angle = end_angle

    # Legend on the right side
    legend_x = 280
    legend_y = 80
    for i, (name, percent) in enumerate(segments):
        # Color box
        draw.rectangle([legend_x, legend_y, legend_x + 15, legend_y + 15], fill=colors[i])
        # Label
        draw.text((legend_x + 20, legend_y), f"{name} ({percent}%)", fill='#333333')
        legend_y += 25

    # Total at bottom
    draw.text((110, 310), "Total: 100%", fill='#666666')

    # Convert to base64
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return base64.standard_b64encode(buffer.getvalue()).decode('utf-8'), actual_data


def analyze_chart(client: OllamaClient, image_base64: str, prompt: str) -> dict:
    """Analyze a chart image (PNG format)."""

    message = {
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",  # PNG, not SVG!
                    "data": image_base64
                }
            },
            {
                "type": "text",
                "text": prompt
            }
        ]
    }

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        messages=[message]
    )

    return {
        "prompt": prompt,
        "response": response.content[0].text,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens
    }


def verify_extraction(extracted: str, actual: dict) -> dict:
    """Check how accurately Claude extracted the data."""
    verification = {
        "title_mentioned": actual["title"].lower() in extracted.lower(),
        "values_found": []
    }

    for key, value in actual["data"].items():
        # Check if both the key and approximate value appear
        key_found = key.lower() in extracted.lower()

        # For numbers, check various formats
        if isinstance(value, int):
            value_found = (
                str(value) in extracted or
                f"${value}" in extracted or
                f"{value}K" in extracted or
                f"{value}%" in extracted or
                f"${value//1000}K" in extracted or
                f"${value//1000}k" in extracted
            )
        else:
            value_found = str(value) in extracted

        verification["values_found"].append({
            "key": key,
            "expected_value": value,
            "key_found": key_found,
            "value_found": value_found
        })

    return verification


def demonstrate_chart_analysis():
    """Demonstrate chart understanding capabilities."""

    print("="*60)
    print("CHART ANALYSIS: Extracting Data from Visualizations")
    print("="*60)

    client = get_client()
    results = []

    # Test 1: Bar chart data extraction
    print("\n" + "="*60)
    print("TEST 1: Bar Chart Data Extraction")
    print("="*60)

    bar_chart, bar_data = create_sales_chart()

    print(f"\n📊 ACTUAL DATA (for verification):")
    for month, value in bar_data["data"].items():
        print(f"   {month}: ${value:,}")

    print("\n" + "-"*40)
    print("UNDER THE HOOD: What Claude is doing")
    print("-"*40)
    print("""
    ┌─────────────────────────────────────────────────────────┐
    │               CHART UNDERSTANDING                       │
    │                                                         │
    │  1. STRUCTURE RECOGNITION                              │
    │     - Identifies chart type (bar chart)                │
    │     - Finds axes, labels, title                        │
    │     - Locates data elements (bars)                     │
    │                                                         │
    │  2. VALUE EXTRACTION                                   │
    │     - Reads text labels on bars ($45K, $52K, etc.)    │
    │     - Or estimates from bar heights vs axis            │
    │     - Associates values with categories                │
    │                                                         │
    │  3. PATTERN RECOGNITION                                │
    │     - Identifies trends (increasing, decreasing)       │
    │     - Spots outliers (Jun is highest)                 │
    │     - Understands relationships                        │
    │                                                         │
    │  The model learned these patterns from millions of    │
    │  charts during training!                               │
    └─────────────────────────────────────────────────────────┘
    """)

    result1 = analyze_chart(
        client,
        bar_chart,
        """Analyze this bar chart and extract all data:
1. What is the chart title?
2. List each month and its exact value
3. What is the total across all months?
4. Which month had the highest revenue?
5. What is the overall trend?

Provide the extracted data in a structured format."""
    )
    results.append({"test": "bar_chart", **result1, "actual_data": bar_data})

    print(f"\n🤖 Claude's extraction:")
    print("-" * 40)
    print(result1['response'])

    # Verify extraction
    verification1 = verify_extraction(result1['response'], bar_data)
    print(f"\n✅ Verification:")
    print(f"   Title found: {verification1['title_mentioned']}")
    for v in verification1['values_found']:
        status = "✅" if v['value_found'] else "❌"
        print(f"   {v['key']}: {status} (expected {v['expected_value']})")

    # Test 2: Pie chart analysis
    print("\n" + "="*60)
    print("TEST 2: Pie Chart Analysis")
    print("="*60)

    pie_chart, pie_data = create_pie_chart()

    print(f"\n📊 ACTUAL DATA (for verification):")
    for product, percent in pie_data["data"].items():
        print(f"   {product}: {percent}%")

    result2 = analyze_chart(
        client,
        pie_chart,
        """Analyze this pie chart:
1. What is being measured?
2. List each segment with its percentage
3. What is the largest segment?
4. What is the smallest segment?
5. Do the percentages add up to 100%?"""
    )
    results.append({"test": "pie_chart", **result2, "actual_data": pie_data})

    print(f"\n🤖 Claude's extraction:")
    print("-" * 40)
    print(result2['response'])

    verification2 = verify_extraction(result2['response'], pie_data)
    print(f"\n✅ Verification:")
    print(f"   Title found: {verification2['title_mentioned']}")
    for v in verification2['values_found']:
        status = "✅" if v['value_found'] else "❌"
        print(f"   {v['key']}: {status} (expected {v['expected_value']}%)")

    # Summary
    print("\n" + "="*60)
    print("CHART ANALYSIS: Summary")
    print("="*60)

    print(f"""
TESTS COMPLETED: 2

WHAT CLAUDE EXTRACTED:

Bar Chart:
- Title: {"✅" if verification1['title_mentioned'] else "❌"}
- Values: {sum(1 for v in verification1['values_found'] if v['value_found'])}/{len(verification1['values_found'])} correct

Pie Chart:
- Title: {"✅" if verification2['title_mentioned'] else "❌"}
- Values: {sum(1 for v in verification2['values_found'] if v['value_found'])}/{len(verification2['values_found'])} correct

CHART TYPES CLAUDE UNDERSTANDS:
✅ Bar charts (vertical and horizontal)
✅ Line charts
✅ Pie charts
✅ Scatter plots
✅ Area charts
✅ Combo charts
✅ Tables (as images)

HOW IT WORKS - The Visual Math:

For bar charts:
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  Claude sees:     Claude reasons:                          │
│                                                             │
│   ┌──┐            "Bar height is ~45% of max axis"        │
│   │  │            "Max axis = $100K"                       │
│   │  │ ─────────▶ "Therefore value ≈ $45K"                │
│   │  │            "Label confirms: $45K ✓"                 │
│   └──┘                                                      │
│   Jan                                                       │
│                                                             │
│  Visual estimation + label reading = accurate extraction   │
└─────────────────────────────────────────────────────────────┘

PRACTICAL APPLICATIONS:
- Financial report analysis
- Research paper figures
- Dashboard screenshots
- Infographic data extraction
- Automated report generation

→ Next: See 03-visual-reasoning/ for complex visual analysis
""")

    # Save results
    with open("results/chart_analysis_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/chart_analysis_results.json")

    return results


if __name__ == "__main__":
    demonstrate_chart_analysis()