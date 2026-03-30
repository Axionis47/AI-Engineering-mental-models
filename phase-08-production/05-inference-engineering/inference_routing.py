"""
Inference routing and fallback demo.
"""

from dataclasses import dataclass
import random


@dataclass
class ModelRoute:
    name: str
    quality: float
    cost: float
    max_tokens: int


ROUTES = [
    ModelRoute("fast", quality=0.7, cost=0.4, max_tokens=600),
    ModelRoute("balanced", quality=0.85, cost=1.2, max_tokens=1200),
    ModelRoute("premium", quality=0.95, cost=4.0, max_tokens=2000),
]


def choose_route(task_complexity: float) -> ModelRoute:
    if task_complexity < 0.3:
        return ROUTES[0]
    if task_complexity < 0.7:
        return ROUTES[1]
    return ROUTES[2]


def run(task: str, complexity: float) -> str:
    route = choose_route(complexity)

    # simulate occasional failure for fast route
    if route.name == "fast" and random.random() < 0.3:
        return fallback(task, complexity)

    return f"route={route.name} tokens={route.max_tokens} -> ok"


def fallback(task: str, complexity: float) -> str:
    route = ROUTES[1]
    return f"route=fallback:{route.name} tokens={route.max_tokens} -> ok"


def main() -> None:
    tasks = [
        ("summarize", 0.2),
        ("classify", 0.5),
        ("plan", 0.8),
    ]

    for t, c in tasks:
        print(t, "->", run(t, c))


if __name__ == "__main__":
    main()
