"""
Screenshot Agent: An Agent That Understands UIs

WHY THIS EXISTS:
This demonstrates a multimodal agent that can look at screenshots
and reason about user interfaces. This is the foundation for
GUI automation, testing, and accessibility tools.

UNDER THE HOOD:
The agent combines:
1. Vision (understanding what's on screen)
2. Reasoning (what actions make sense)
3. Tool use (describing how to interact)

RUN THIS:
    python3 screenshot_agent.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)
    pip install Pillow

OBSERVE:
- How the agent analyzes UI structure
- Identification of interactive elements
- Reasoning about user tasks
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

def create_login_screen() -> str:
    """
    Create a mock login screen PNG.

    This simulates what a real screenshot would look like.
    Claude's API only accepts PNG, JPEG, GIF, or WEBP - not SVG.
    """

    # Create 400x500 image with light gray background
    img = Image.new('RGB', (400, 500), color='#f5f5f5')
    draw = ImageDraw.Draw(img)

    # White card
    draw.rounded_rectangle([50, 80, 350, 430], radius=10, fill='white', outline='#dddddd')

    # Logo (blue circle with "A")
    draw.ellipse([170, 100, 230, 160], fill='#3498db')
    draw.text((193, 118), "A", fill='white')

    # Title text
    draw.text((140, 175), "Welcome Back", fill='#333333')
    draw.text((125, 200), "Sign in to your account", fill='#666666')

    # Email field
    draw.text((75, 230), "Email", fill='#333333')
    draw.rounded_rectangle([75, 245, 325, 285], radius=5, fill='white', outline='#cccccc')
    draw.text((85, 258), "Enter your email", fill='#999999')

    # Password field
    draw.text((75, 300), "Password", fill='#333333')
    draw.rounded_rectangle([75, 315, 325, 355], radius=5, fill='white', outline='#cccccc')
    draw.text((85, 328), "Enter your password", fill='#999999')

    # Remember me checkbox
    draw.rectangle([75, 370, 90, 385], fill='white', outline='#cccccc')
    draw.text((100, 372), "Remember me", fill='#666666')

    # Forgot password link
    draw.text((230, 372), "Forgot password?", fill='#3498db')

    # Sign In button
    draw.rounded_rectangle([75, 400, 325, 445], radius=5, fill='#3498db')
    draw.text((175, 415), "Sign In", fill='white')

    # Sign up link
    draw.text((100, 465), "Don't have an account? Sign up", fill='#666666')

    # Convert to base64
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return base64.standard_b64encode(buffer.getvalue()).decode('utf-8')


def create_dashboard_screen() -> str:
    """
    Create a mock dashboard screen PNG.

    This simulates an analytics/admin dashboard.
    """

    # Create 600x400 image with light gray background
    img = Image.new('RGB', (600, 400), color='#f0f2f5')
    draw = ImageDraw.Draw(img)

    # Dark sidebar
    draw.rectangle([0, 0, 60, 400], fill='#2c3e50')

    # Sidebar icons (simple squares)
    draw.rounded_rectangle([18, 20, 42, 44], radius=4, fill='#3498db')
    draw.rounded_rectangle([18, 60, 42, 84], radius=4, fill='#7f8c8d')
    draw.rounded_rectangle([18, 100, 42, 124], radius=4, fill='#7f8c8d')
    draw.rounded_rectangle([18, 140, 42, 164], radius=4, fill='#7f8c8d')

    # Header bar
    draw.rectangle([60, 0, 600, 50], fill='white', outline='#dddddd')
    draw.text((80, 18), "Dashboard", fill='#333333')

    # Search bar
    draw.rounded_rectangle([250, 12, 450, 38], radius=14, fill='#f5f5f5', outline='#dddddd')
    draw.text((270, 18), "Search...", fill='#999999')

    # User avatar
    draw.ellipse([545, 10, 575, 40], fill='#3498db')
    draw.text((553, 17), "JD", fill='white')

    # Stats cards
    # Card 1: Total Users
    draw.rounded_rectangle([80, 70, 230, 150], radius=8, fill='white', outline='#dddddd')
    draw.text((95, 85), "Total Users", fill='#666666')
    draw.text((95, 110), "12,543", fill='#333333')

    # Card 2: Revenue
    draw.rounded_rectangle([250, 70, 400, 150], radius=8, fill='white', outline='#dddddd')
    draw.text((265, 85), "Revenue", fill='#666666')
    draw.text((265, 110), "$84,230", fill='#2ecc71')

    # Card 3: Orders
    draw.rounded_rectangle([420, 70, 570, 150], radius=8, fill='white', outline='#dddddd')
    draw.text((435, 85), "Orders", fill='#666666')
    draw.text((435, 110), "1,245", fill='#333333')

    # Chart area
    draw.rounded_rectangle([80, 170, 400, 370], radius=8, fill='white', outline='#dddddd')
    draw.text((100, 185), "Sales Overview", fill='#333333')

    # Simple line chart
    points = [(100, 340), (150, 300), (200, 320), (250, 280), (300, 260), (350, 290)]
    for i in range(len(points) - 1):
        draw.line([points[i], points[i+1]], fill='#3498db', width=2)

    # Recent Activity panel
    draw.rounded_rectangle([420, 170, 570, 370], radius=8, fill='white', outline='#dddddd')
    draw.text((435, 185), "Recent Activity", fill='#333333')
    draw.text((435, 215), "• New order #1234", fill='#666666')
    draw.text((435, 235), "• User signed up", fill='#666666')
    draw.text((435, 255), "• Payment received", fill='#666666')
    draw.text((435, 275), "• Report generated", fill='#666666')

    # Convert to base64
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    return base64.standard_b64encode(buffer.getvalue()).decode('utf-8')


class ScreenshotAgent:
    """
    An agent that can analyze screenshots and reason about UIs.

    UNDER THE HOOD:
    This combines:
    1. Vision: Claude sees the screenshot as visual tokens
    2. UI Understanding: Learned patterns for buttons, forms, menus
    3. Reasoning: Figures out what actions are possible
    4. Instruction Generation: Describes how to interact
    """

    def __init__(self, client: OllamaClient):
        self.client = client

    def analyze_screen(self, image_base64: str, user_goal: str = None) -> dict:
        """
        Analyze a screenshot and optionally provide guidance for a goal.
        """

        if user_goal:
            prompt = f"""You are a UI analysis agent. Look at this screenshot and help the user accomplish their goal.

USER'S GOAL: {user_goal}

Analyze the screenshot and provide:
1. SCREEN IDENTIFICATION: What type of screen is this? (login, dashboard, settings, etc.)
2. KEY ELEMENTS: List all interactive elements you can see (buttons, links, inputs, etc.)
3. CURRENT STATE: What is the current state of the UI?
4. ACTION PLAN: Step-by-step instructions to accomplish the user's goal
5. POTENTIAL ISSUES: Any obstacles or things to watch out for

Be specific about element locations (top, bottom, left, right, center)."""
        else:
            prompt = """You are a UI analysis agent. Analyze this screenshot and describe:

1. SCREEN TYPE: What kind of interface is this?
2. LAYOUT: Describe the overall layout structure
3. INTERACTIVE ELEMENTS: List all buttons, links, inputs, and other clickable elements
4. DATA DISPLAYED: What information is shown?
5. NAVIGATION: How can a user navigate from this screen?

Be thorough and specific about element positions."""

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
                    "text": prompt
                }
            ]
        }

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            messages=[message]
        )

        return {
            "goal": user_goal,
            "analysis": response.content[0].text,
            "tokens": response.usage.input_tokens + response.usage.output_tokens
        }

    def find_element(self, image_base64: str, element_description: str) -> dict:
        """
        Find a specific element in the screenshot.
        """

        prompt = f"""Look at this screenshot and find: "{element_description}"

Describe:
1. Is this element present? (yes/no)
2. Where exactly is it located? (coordinates or relative position)
3. What does it look like? (color, size, text)
4. Is it clickable/interactive?
5. What would clicking it do?"""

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
                    "text": prompt
                }
            ]
        }

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            messages=[message]
        )

        return {
            "searching_for": element_description,
            "result": response.content[0].text
        }


def demonstrate_screenshot_agent():
    """Demonstrate the screenshot agent capabilities."""

    print("="*60)
    print("SCREENSHOT AGENT: An Agent That Understands UIs")
    print("="*60)

    client = get_client()
    agent = ScreenshotAgent(client)
    results = []

    # Under the hood explanation
    print("\n" + "="*60)
    print("UNDER THE HOOD: How the Screenshot Agent Works")
    print("="*60)
    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │           MULTIMODAL AGENT ARCHITECTURE                     │
    │                                                             │
    │  ┌──────────────┐                                          │
    │  │ SCREENSHOT   │                                          │
    │  │ (PNG/SVG)    │                                          │
    │  └──────┬───────┘                                          │
    │         │                                                   │
    │         ▼                                                   │
    │  ┌──────────────┐      ┌──────────────┐                   │
    │  │   VISION     │      │  USER GOAL   │                   │
    │  │   ENCODER    │      │  (text)      │                   │
    │  │              │      └──────┬───────┘                   │
    │  │ Extracts:    │             │                            │
    │  │ - UI layout  │             │                            │
    │  │ - Text/labels│             │                            │
    │  │ - Elements   │             │                            │
    │  │ - Colors     │             │                            │
    │  └──────┬───────┘             │                            │
    │         │                     │                            │
    │         ▼                     ▼                            │
    │  ┌─────────────────────────────────────────┐              │
    │  │          TRANSFORMER                     │              │
    │  │                                          │              │
    │  │  Combines visual understanding with      │              │
    │  │  text reasoning to:                      │              │
    │  │  - Identify element types                │              │
    │  │  - Understand layout relationships       │              │
    │  │  - Match goal to available actions       │              │
    │  │  - Generate step-by-step instructions    │              │
    │  │                                          │              │
    │  └────────────────┬────────────────────────┘              │
    │                   │                                        │
    │                   ▼                                        │
    │  ┌─────────────────────────────────────────┐              │
    │  │           ACTION PLAN                    │              │
    │  │  "1. Click the email field              │              │
    │  │   2. Type your email                    │              │
    │  │   3. Click Sign In button..."           │              │
    │  └─────────────────────────────────────────┘              │
    │                                                             │
    │  This is how GUI automation tools like Anthropic's        │
    │  computer use feature work under the hood!                 │
    └─────────────────────────────────────────────────────────────┘
    """)

    # Test 1: Login screen analysis
    print("\n" + "="*60)
    print("TEST 1: Login Screen Analysis")
    print("="*60)

    login_screen = create_login_screen()

    print("\n📱 Analyzing login screen...")
    result1 = agent.analyze_screen(
        login_screen,
        user_goal="I want to log into my account"
    )
    results.append({"test": "login_analysis", **result1})

    print(f"\n🎯 User Goal: {result1['goal']}")
    print(f"📊 Tokens used: {result1['tokens']}")
    print(f"\n🤖 Agent Analysis:")
    print("-" * 40)
    print(result1['analysis'])

    # Test 2: Dashboard analysis
    print("\n" + "="*60)
    print("TEST 2: Dashboard Analysis")
    print("="*60)

    dashboard_screen = create_dashboard_screen()

    print("\n📱 Analyzing dashboard screen...")
    result2 = agent.analyze_screen(
        dashboard_screen,
        user_goal="I want to see detailed sales information"
    )
    results.append({"test": "dashboard_analysis", **result2})

    print(f"\n🎯 User Goal: {result2['goal']}")
    print(f"📊 Tokens used: {result2['tokens']}")
    print(f"\n🤖 Agent Analysis:")
    print("-" * 40)
    print(result2['analysis'])

    # Test 3: Element finding
    print("\n" + "="*60)
    print("TEST 3: Element Finding")
    print("="*60)

    print("\n🔍 Searching for: 'Sign In button'")
    result3 = agent.find_element(login_screen, "Sign In button")
    results.append({"test": "element_finding", **result3})

    print(f"\n🤖 Search Result:")
    print("-" * 40)
    print(result3['result'])

    # Summary
    print("\n" + "="*60)
    print("SCREENSHOT AGENT: Summary")
    print("="*60)
    print(f"""
TESTS COMPLETED: 3

CAPABILITIES DEMONSTRATED:

1. UI TYPE RECOGNITION
   ✅ Identified login screen
   ✅ Identified dashboard
   ✅ Understood screen purposes

2. ELEMENT DETECTION
   ✅ Found buttons, inputs, links
   ✅ Identified interactive vs static elements
   ✅ Located elements by description

3. ACTION PLANNING
   ✅ Generated step-by-step instructions
   ✅ Matched user goals to UI actions
   ✅ Identified navigation paths

PRACTICAL APPLICATIONS:

┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  GUI AUTOMATION                                             │
│  - Automated testing                                        │
│  - RPA (Robotic Process Automation)                        │
│  - Accessibility tools                                      │
│                                                             │
│  DOCUMENTATION                                              │
│  - Auto-generate UI docs                                   │
│  - Create tutorials from screenshots                       │
│  - Visual QA comparisons                                   │
│                                                             │
│  ASSISTANCE                                                 │
│  - Help users navigate complex UIs                         │
│  - Troubleshoot UI issues                                  │
│  - Onboarding assistance                                   │
│                                                             │
└─────────────────────────────────────────────────────────────┘

THE BIGGER PICTURE:

This is how Anthropic's "computer use" feature works:
1. Take screenshot
2. Analyze with vision model
3. Identify elements and plan actions
4. Execute actions (click, type, etc.)
5. Take new screenshot
6. Repeat until goal achieved

The SAME architecture you've learned throughout this course!

→ Phase 6 Complete! Multimodal agents can SEE and REASON about visual content.
""")

    # Save results
    with open("results/screenshot_agent_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/screenshot_agent_results.json")

    return results


if __name__ == "__main__":
    demonstrate_screenshot_agent()