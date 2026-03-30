"""
Routing + budget demo.

Simulates cost decisions without calling any external API.
"""

from dataclasses import dataclass
import random


@dataclass
class Model:
    name: str
    cost_per_1k: float
    quality: float  # 0-1


MODELS = [
    Model("cheap", cost_per_1k=0.5, quality=0.70),
    Model("mid", cost_per_1k=1.5, quality=0.85),
    Model("premium", cost_per_1k=5.0, quality=0.95),
]


def route(task_complexity: float, budget: float) -> Model:
    # Prefer the cheapest model that meets quality need
    quality_needed = 0.6 + (task_complexity * 0.4)
    candidates = [m for m in MODELS if m.quality >= quality_needed and m.cost_per_1k <= budget]
    if candidates:
        return sorted(candidates, key=lambda m: m.cost_per_1k)[0]
    # fallback: best quality within budget
    within_budget = [m for m in MODELS if m.cost_per_1k <= budget]
    return max(within_budget, key=lambda m: m.quality) if within_budget else MODELS[0]


def main() -> None:
    for i in range(5):
        complexity = round(random.uniform(0.1, 0.9), 2)
        budget = random.choice([0.5, 1.5, 5.0])
        model = route(complexity, budget)
        print(f"task {i+1}: complexity={complexity} budget={budget} -> {model.name}")


if __name__ == "__main__":
    main()
