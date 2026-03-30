"""
OCR Extraction: Reading Text from Images

WHY THIS EXISTS:
This demonstrates Claude's OCR (Optical Character Recognition) capabilities.
Claude can read text from images - handwritten, printed, or stylized.

UNDER THE HOOD:
The vision encoder has learned to:
1. Identify regions containing text
2. Recognize character shapes
3. Understand text layout (paragraphs, columns, tables)
4. Handle various fonts, sizes, and orientations

RUN THIS:
    python3 ocr_extraction.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)
    pip install Pillow

OBSERVE:
- How accurately Claude reads different text styles
- Understanding of document structure
- Extraction of formatted data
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

def create_receipt_image() -> tuple[str, dict]:
    """
    Create a mock receipt image for OCR testing.

    Returns both the base64 image and the actual data for verification.
    """

    actual_data = {
        "store": "ACME GROCERY",
        "date": "Feb 06, 2024",
        "items": [
            {"name": "Organic Milk", "price": 5.99},
            {"name": "Whole Wheat Bread", "price": 3.49},
            {"name": "Bananas (2 lb)", "price": 2.18},
            {"name": "Coffee Beans", "price": 12.99},
        ],
        "subtotal": 24.65,
        "tax": 2.47,
        "total": 27.12
    }

    # Create receipt-style image
    img = Image.new('RGB', (300, 450), color='white')
    draw = ImageDraw.Draw(img)

    # Add slight texture/noise for realism
    for x in range(0, 300, 3):
        for y in range(0, 450, 3):
            if (x + y) % 7 == 0:
                draw.point((x, y), fill='#f5f5f5')

    # Store name (centered)
    draw.text((70, 20), "ACME GROCERY", fill='black')
    draw.text((85, 45), "123 Main Street", fill='#444444')
    draw.text((75, 65), "Anytown, USA 12345", fill='#444444')

    # Divider
    draw.line([(20, 95), (280, 95)], fill='#cccccc', width=1)

    # Date and receipt number
    draw.text((20, 105), "Date: Feb 06, 2024", fill='black')
    draw.text((20, 125), "Receipt #: 10847", fill='#666666')

    # Divider
    draw.line([(20, 150), (280, 150)], fill='#cccccc', width=1)

    # Items header
    draw.text((20, 160), "ITEM", fill='black')
    draw.text((230, 160), "PRICE", fill='black')

    # Items
    y = 185
    for item in actual_data["items"]:
        draw.text((20, y), item["name"], fill='black')
        draw.text((235, y), f"${item['price']:.2f}", fill='black')
        y += 25

    # Divider before totals
    draw.line([(20, y + 5), (280, y + 5)], fill='#cccccc', width=1)

    # Subtotal, tax, total
    y += 20
    draw.text((20, y), "Subtotal:", fill='black')
    draw.text((230, y), f"${actual_data['subtotal']:.2f}", fill='black')

    y += 25
    draw.text((20, y), "Tax (10%):", fill='black')
    draw.text((235, y), f"${actual_data['tax']:.2f}", fill='black')

    # Final divider
    y += 25
    draw.line([(20, y), (280, y)], fill='black', width=2)

    # Total (bold-ish by drawing twice offset)
    y += 10
    draw.text((20, y), "TOTAL:", fill='black')
    draw.text((21, y), "TOTAL:", fill='black')  # Pseudo-bold
    draw.text((225, y), f"${actual_data['total']:.2f}", fill='black')
    draw.text((226, y), f"${actual_data['total']:.2f}", fill='black')

    # Footer
    y += 40
    draw.text((70, y), "Thank you for shopping!", fill='#666666')
    draw.text((60, y + 20), "Please come again soon", fill='#666666')

    # Convert to base64
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return base64.standard_b64encode(buffer.getvalue()).decode('utf-8'), actual_data


def create_business_card_image() -> tuple[str, dict]:
    """
    Create a mock business card image for OCR testing.
    """

    actual_data = {
        "name": "Jane Smith",
        "title": "Senior Software Engineer",
        "company": "TechCorp Inc.",
        "email": "jane.smith@techcorp.com",
        "phone": "(555) 123-4567",
        "website": "www.techcorp.com"
    }

    # Business card dimensions (standard 3.5 x 2 inches at 100 DPI)
    img = Image.new('RGB', (350, 200), color='#1a1a2e')
    draw = ImageDraw.Draw(img)

    # Company logo area (simple circle)
    draw.ellipse([20, 20, 60, 60], fill='#e94560')

    # Name
    draw.text((80, 25), "Jane Smith", fill='white')

    # Title
    draw.text((80, 50), "Senior Software Engineer", fill='#aaaaaa')

    # Divider
    draw.line([(20, 90), (330, 90)], fill='#444466', width=1)

    # Company
    draw.text((20, 105), "TechCorp Inc.", fill='#e94560')

    # Contact info
    draw.text((20, 140), "jane.smith@techcorp.com", fill='#cccccc')
    draw.text((20, 165), "(555) 123-4567", fill='#cccccc')
    draw.text((200, 165), "www.techcorp.com", fill='#cccccc')

    # Convert to base64
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return base64.standard_b64encode(buffer.getvalue()).decode('utf-8'), actual_data


def extract_text(client: OllamaClient, image_base64: str, extraction_prompt: str) -> dict:
    """
    Extract text/data from an image using Claude's vision.
    """

    message = {
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": image_base64
                }
            },
            {
                "type": "text",
                "text": extraction_prompt
            }
        ]
    }

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        messages=[message]
    )

    return {
        "prompt": extraction_prompt,
        "extraction": response.content[0].text,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens
    }


def verify_extraction(extracted: str, actual: dict) -> dict:
    """Check extraction accuracy against known values."""
    results = {}

    for key, value in actual.items():
        if isinstance(value, list):
            # For lists (like items), check if key items appear
            for item in value:
                if isinstance(item, dict):
                    for k, v in item.items():
                        results[f"{key}_{k}_{v}"] = str(v) in extracted
        elif isinstance(value, (int, float)):
            # Check for the number (with some flexibility)
            results[key] = str(value) in extracted or f"{value:.2f}" in extracted
        else:
            results[key] = str(value).lower() in extracted.lower()

    return results


def demonstrate_ocr():
    """Demonstrate OCR extraction capabilities."""

    print("="*60)
    print("OCR EXTRACTION: Reading Text from Images")
    print("="*60)

    client = get_client()
    results = []

    # Under the hood
    print("\n" + "="*60)
    print("UNDER THE HOOD: How Claude Reads Text from Images")
    print("="*60)
    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │                     OCR PIPELINE                            │
    │                                                             │
    │  IMAGE INPUT                                                │
    │       │                                                     │
    │       ▼                                                     │
    │  ┌───────────────────────────────────────┐                 │
    │  │         VISION ENCODER                 │                 │
    │  │                                        │                 │
    │  │  1. Patch extraction (16x16 pixels)   │                 │
    │  │  2. Pattern recognition               │                 │
    │  │  3. Text region detection             │                 │
    │  │  4. Character shape analysis          │                 │
    │  └───────────────────────────────────────┘                 │
    │       │                                                     │
    │       ▼                                                     │
    │  ┌───────────────────────────────────────┐                 │
    │  │     TRANSFORMER ATTENTION              │                 │
    │  │                                        │                 │
    │  │  Visual tokens attend to each other   │                 │
    │  │  to understand:                        │                 │
    │  │  - Reading order (left→right, top→down)│                │
    │  │  - Layout structure (headers, lists)   │                │
    │  │  - Text groupings (paragraphs, tables) │                │
    │  └───────────────────────────────────────┘                 │
    │       │                                                     │
    │       ▼                                                     │
    │  ┌───────────────────────────────────────┐                 │
    │  │     LANGUAGE UNDERSTANDING             │                 │
    │  │                                        │                 │
    │  │  - Context helps resolve ambiguity    │                 │
    │  │  - "1" vs "l" vs "I" from context     │                 │
    │  │  - Format understanding (dates, $)    │                 │
    │  └───────────────────────────────────────┘                 │
    │       │                                                     │
    │       ▼                                                     │
    │  EXTRACTED TEXT + STRUCTURE                                │
    └─────────────────────────────────────────────────────────────┘

    KEY INSIGHT: Unlike traditional OCR that just recognizes characters,
    Claude UNDERSTANDS the content - meaning, structure, and context.
    """)

    # Test 1: Receipt OCR
    print("\n" + "="*60)
    print("TEST 1: Receipt OCR")
    print("="*60)

    receipt_img, receipt_data = create_receipt_image()

    print("\n🧾 Actual receipt data:")
    print(f"   Store: {receipt_data['store']}")
    print(f"   Items: {len(receipt_data['items'])}")
    print(f"   Total: ${receipt_data['total']}")

    result1 = extract_text(
        client,
        receipt_img,
        """Extract all information from this receipt image.
Return the data in a structured format:
1. Store name and address
2. Date and receipt number
3. List of items with prices
4. Subtotal, tax, and total

Be precise with the numbers."""
    )
    results.append({"test": "receipt_ocr", **result1, "actual_data": receipt_data})

    print(f"\n📊 Tokens used: {result1['input_tokens']} input, {result1['output_tokens']} output")
    print(f"\n🤖 Claude's extraction:")
    print("-" * 40)
    print(result1['extraction'])

    # Verify
    verification1 = verify_extraction(result1['extraction'], receipt_data)
    accuracy1 = sum(verification1.values()) / len(verification1) * 100
    print(f"\n✅ Extraction accuracy: {accuracy1:.0f}%")

    # Test 2: Business Card OCR
    print("\n" + "="*60)
    print("TEST 2: Business Card OCR")
    print("="*60)

    card_img, card_data = create_business_card_image()

    print("\n💼 Actual business card data:")
    print(f"   Name: {card_data['name']}")
    print(f"   Title: {card_data['title']}")
    print(f"   Email: {card_data['email']}")

    result2 = extract_text(
        client,
        card_img,
        """Extract all contact information from this business card.
Return:
- Full name
- Job title
- Company name
- Email address
- Phone number
- Website

Format as a contact entry."""
    )
    results.append({"test": "business_card_ocr", **result2, "actual_data": card_data})

    print(f"\n📊 Tokens used: {result2['input_tokens']} input, {result2['output_tokens']} output")
    print(f"\n🤖 Claude's extraction:")
    print("-" * 40)
    print(result2['extraction'])

    # Verify
    verification2 = verify_extraction(result2['extraction'], card_data)
    accuracy2 = sum(verification2.values()) / len(verification2) * 100
    print(f"\n✅ Extraction accuracy: {accuracy2:.0f}%")

    # Summary
    print("\n" + "="*60)
    print("OCR EXTRACTION: Summary")
    print("="*60)
    print(f"""
TESTS COMPLETED: 2

EXTRACTION ACCURACY:
- Receipt: {accuracy1:.0f}%
- Business Card: {accuracy2:.0f}%

WHAT CLAUDE CAN READ:

1. DOCUMENT TYPES
   ✅ Receipts and invoices
   ✅ Business cards
   ✅ Forms and applications
   ✅ Handwritten notes
   ✅ Screenshots and UI text
   ✅ Signs and labels

2. TEXT CHALLENGES HANDLED
   ✅ Various fonts and sizes
   ✅ Mixed layouts (columns, tables)
   ✅ Low contrast text
   ✅ Stylized/decorative fonts
   ✅ Numbers and special characters

3. BEYOND BASIC OCR
   ✅ Understands document structure
   ✅ Extracts meaning, not just text
   ✅ Formats data appropriately
   ✅ Handles ambiguous characters

PRACTICAL APPLICATIONS:
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  AUTOMATION                                                 │
│  - Invoice processing                                       │
│  - Receipt expense tracking                                 │
│  - Form digitization                                        │
│                                                             │
│  DATA ENTRY                                                 │
│  - Contact card scanning                                    │
│  - Document archival                                        │
│  - Legacy system migration                                  │
│                                                             │
│  ACCESSIBILITY                                              │
│  - Image-to-text for screen readers                        │
│  - Document translation                                     │
│  - Content extraction from PDFs                             │
│                                                             │
└─────────────────────────────────────────────────────────────┘

→ Next: See chart_analysis.py for data visualization understanding
""")

    # Save results
    with open("results/ocr_extraction_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/ocr_extraction_results.json")

    return results


if __name__ == "__main__":
    demonstrate_ocr()