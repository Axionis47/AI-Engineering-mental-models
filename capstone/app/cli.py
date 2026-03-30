"""
Simple CLI for the capstone agent.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from capstone.app.agent import CapstoneAgent


def main() -> None:
    agent = CapstoneAgent()
    print("OrbitOps Capstone Agent (type 'exit' to quit)")
    while True:
        user = input("\nYou: ").strip()
        if user.lower() in {"exit", "quit"}:
            break
        result = agent.chat(user)
        print("\nAgent:")
        print(result["text"])


if __name__ == "__main__":
    main()
