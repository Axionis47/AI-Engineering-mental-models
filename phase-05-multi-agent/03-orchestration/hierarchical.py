"""
Hierarchical Orchestration: Manager → Workers

WHY THIS EXISTS:
This shows the "manager/worker" pattern where one agent delegates
to specialists. This is what CrewAI and similar frameworks do.

UNDER THE HOOD:
The "manager" is an LLM call that decides what needs to be done.
Then we make separate LLM calls for each worker with focused prompts.
The manager then synthesizes the results.

RUN THIS:
    python3 hierarchical.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Manager plans and delegates
- Workers execute specialized tasks
- Manager synthesizes final result
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import os
from dotenv import load_dotenv
import json
import time
from dataclasses import dataclass
from typing import List, Dict

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

@dataclass
class WorkerTask:
    """A task assigned to a worker."""
    worker_role: str
    task_description: str
    priority: int


@dataclass
class WorkerResult:
    """Result from a worker."""
    worker_role: str
    task: str
    output: str
    time_seconds: float


class HierarchicalSystem:
    """
    A hierarchical multi-agent system with a manager and workers.

    UNDER THE HOOD - What's REALLY happening:
    1. "Manager" = LLM call that plans and creates subtasks
    2. "Workers" = LLM calls with specialized prompts
    3. "Synthesis" = Another LLM call to combine results

    It's the same Claude model doing everything, just with
    different prompts for different "roles".
    """

    def __init__(self, client: OllamaClient):
        self.client = client
        self.workers = {
            "researcher": "You find facts, data, and evidence. Be thorough and specific.",
            "critic": "You identify problems, risks, and counterarguments. Be skeptical.",
            "creative": "You generate ideas, solutions, and possibilities. Be innovative.",
            "summarizer": "You distill information into clear, concise summaries. Be brief."
        }

    def manager_plan(self, task: str) -> List[WorkerTask]:
        """
        Manager creates a plan and delegates tasks.

        UNDER THE HOOD:
        This is a single LLM call asking Claude to act as a "manager"
        and break down the task into subtasks for different workers.
        """

        print("\n" + "="*60)
        print("📋 MANAGER PLANNING PHASE")
        print("="*60)

        worker_list = ", ".join(self.workers.keys())

        prompt = f"""You are a project manager. You have these workers available:
{json.dumps(self.workers, indent=2)}

TASK TO ACCOMPLISH:
{task}

Create a plan by assigning subtasks to workers. Respond in this exact JSON format:
{{
    "plan_summary": "Brief description of your approach",
    "assignments": [
        {{"worker_role": "researcher", "task_description": "Specific task for this worker", "priority": 1}},
        {{"worker_role": "critic", "task_description": "Specific task for this worker", "priority": 2}}
    ]
}}

Choose 2-4 workers. Assign clear, specific tasks. Set priorities (1=first, 2=second, etc.)."""

        print("Sending planning request to LLM (manager persona)...")

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )

        # Parse the plan
        try:
            # Extract JSON from response
            response_text = response.content[0].text
            # Find JSON in response
            start = response_text.find('{')
            end = response_text.rfind('}') + 1
            plan_json = json.loads(response_text[start:end])

            print(f"\n✅ Manager created plan:")
            print(f"   Summary: {plan_json['plan_summary']}")
            print(f"   Workers assigned: {len(plan_json['assignments'])}")

            tasks = [
                WorkerTask(
                    worker_role=a["worker_role"],
                    task_description=a["task_description"],
                    priority=a["priority"]
                )
                for a in plan_json["assignments"]
            ]

            # Sort by priority
            tasks.sort(key=lambda t: t.priority)

            return tasks

        except Exception as e:
            print(f"❌ Failed to parse plan: {e}")
            # Fallback plan
            return [
                WorkerTask("researcher", f"Research: {task}", 1),
                WorkerTask("summarizer", "Summarize the findings", 2)
            ]

    def execute_worker(self, worker_task: WorkerTask, context: str = "") -> WorkerResult:
        """
        Execute a worker's task.

        UNDER THE HOOD:
        This is an LLM call with a specialized prompt based on the worker role.
        The "worker" is just Claude with a different persona prompt.
        """

        role_prompt = self.workers.get(worker_task.worker_role, "You are a helpful assistant.")

        prompt = f"""ROLE: {worker_task.worker_role.upper()}
{role_prompt}

{f'CONTEXT FROM PREVIOUS WORK:{chr(10)}{context}{chr(10)}{chr(10)}' if context else ''}YOUR TASK:
{worker_task.task_description}

Provide your output. Be thorough but focused on YOUR specific role."""

        start_time = time.time()

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )

        elapsed = time.time() - start_time

        return WorkerResult(
            worker_role=worker_task.worker_role,
            task=worker_task.task_description,
            output=response.content[0].text,
            time_seconds=elapsed
        )

    def manager_synthesize(self, task: str, worker_results: List[WorkerResult]) -> str:
        """
        Manager synthesizes all worker outputs into final result.

        UNDER THE HOOD:
        Another LLM call where Claude acts as a "manager" reviewing
        and combining the work of the "workers" (previous LLM calls).
        """

        print("\n" + "="*60)
        print("📋 MANAGER SYNTHESIS PHASE")
        print("="*60)

        results_text = "\n\n".join([
            f"=== {r.worker_role.upper()} OUTPUT ===\n{r.output}"
            for r in worker_results
        ])

        prompt = f"""You are a project manager. Your workers have completed their tasks.

ORIGINAL TASK:
{task}

WORKER OUTPUTS:
{results_text}

Now synthesize all the worker outputs into a cohesive final response.
Combine the best insights from each worker into a unified answer.
Be comprehensive but clear."""

        print("Sending synthesis request to LLM (manager persona)...")

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}]
        )

        return response.content[0].text

    def run(self, task: str) -> Dict:
        """
        Run the full hierarchical workflow.

        UNDER THE HOOD - The Complete Flow:
        1. LLM Call #1: Manager plans (decides which workers, what tasks)
        2. LLM Calls #2-N: Each worker executes their task
        3. LLM Call #N+1: Manager synthesizes everything

        All "agents" are the same Claude model with different prompts!
        """

        print("\n" + "="*60)
        print("UNDER THE HOOD: Hierarchical Agent System")
        print("="*60)
        print("""
    ┌─────────────────────────────────────────────────────────────┐
    │                     HIERARCHICAL FLOW                       │
    │                                                             │
    │                    ┌──────────────┐                        │
    │                    │   MANAGER    │                        │
    │                    │   (Plan)     │ ← LLM Call #1          │
    │                    └──────┬───────┘                        │
    │                           │                                 │
    │              ┌────────────┼────────────┐                   │
    │              ▼            ▼            ▼                   │
    │        ┌──────────┐ ┌──────────┐ ┌──────────┐             │
    │        │ Worker 1 │ │ Worker 2 │ │ Worker 3 │             │
    │        │(Research)│ │ (Critic) │ │(Creative)│             │
    │        └────┬─────┘ └────┬─────┘ └────┬─────┘             │
    │             │            │            │                    │
    │             │  LLM Calls #2, #3, #4   │                    │
    │             │            │            │                    │
    │              └────────────┼────────────┘                   │
    │                           ▼                                 │
    │                    ┌──────────────┐                        │
    │                    │   MANAGER    │                        │
    │                    │ (Synthesize) │ ← LLM Call #5          │
    │                    └──────────────┘                        │
    │                           │                                 │
    │                           ▼                                 │
    │                    FINAL OUTPUT                            │
    │                                                             │
    │  TRUTH: All boxes are the SAME Claude model!               │
    │  The structure comes from prompt engineering.              │
    └─────────────────────────────────────────────────────────────┘
        """)

        total_start = time.time()

        # Phase 1: Manager plans
        worker_tasks = self.manager_plan(task)

        # Phase 2: Execute workers
        print("\n" + "="*60)
        print("👷 WORKER EXECUTION PHASE")
        print("="*60)

        worker_results = []
        context = ""

        for i, wt in enumerate(worker_tasks, 1):
            print(f"\n[Worker {i}/{len(worker_tasks)}] {wt.worker_role.upper()}")
            print(f"   Task: {wt.task_description[:60]}...")

            result = self.execute_worker(wt, context)
            worker_results.append(result)

            # Build context for next workers
            context += f"\n\n{wt.worker_role} output:\n{result.output[:500]}..."

            print(f"   ✅ Completed in {result.time_seconds:.1f}s")
            print(f"   Output preview: {result.output[:100]}...")

        # Phase 3: Manager synthesizes
        final_output = self.manager_synthesize(task, worker_results)

        total_time = time.time() - total_start

        return {
            "task": task,
            "approach": "hierarchical",
            "phases": {
                "planning": {"workers_assigned": len(worker_tasks)},
                "execution": [
                    {"worker": r.worker_role, "time": r.time_seconds, "output_length": len(r.output)}
                    for r in worker_results
                ],
                "synthesis": {"output_length": len(final_output)}
            },
            "worker_results": [
                {"role": r.worker_role, "task": r.task, "output": r.output}
                for r in worker_results
            ],
            "final_output": final_output,
            "total_time_seconds": total_time,
            "total_llm_calls": 2 + len(worker_tasks)  # plan + workers + synthesize
        }


def demonstrate_hierarchical():
    """Demonstrate hierarchical orchestration."""

    print("="*60)
    print("HIERARCHICAL ORCHESTRATION: Manager → Workers")
    print("="*60)

    client = get_client()

    task = """Evaluate whether remote work is beneficial for companies.
    Consider productivity, employee satisfaction, costs, and challenges.
    Provide a balanced analysis with a recommendation."""

    print(f"\nTask: {task[:80]}...")

    # Run hierarchical system
    system = HierarchicalSystem(client)
    result = system.run(task)

    # Summary
    print("\n" + "="*60)
    print("HIERARCHICAL APPROACH: Summary")
    print("="*60)

    print(f"""
WHAT HAPPENED:
1. Manager planned and assigned tasks to {len(result['phases']['execution'])} workers
2. Each worker executed their specialized task
3. Manager synthesized all outputs

STATISTICS:
- Total LLM calls: {result['total_llm_calls']}
- Total time: {result['total_time_seconds']:.1f}s
- Workers used: {[w['worker'] for w in result['phases']['execution']]}

THE HIERARCHICAL PATTERN:

    Manager (Plans)
        │
        ├── Assigns task to Worker A
        ├── Assigns task to Worker B
        └── Assigns task to Worker C
                │
                ▼
    Workers Execute (potentially in parallel)
                │
                ▼
    Manager (Synthesizes results)

WHY THIS WORKS:
1. DYNAMIC PLANNING: Manager decides what's needed
2. SPECIALIZATION: Each worker focuses on one thing
3. SYNTHESIS: Manager creates coherent final output
4. FLEXIBILITY: Can add/remove workers as needed

UNDER THE HOOD:
- "Manager planning" = LLM call with planning prompt
- "Worker execution" = LLM calls with role prompts
- "Manager synthesis" = LLM call combining everything

It's all the SAME model. The magic is structured prompting.

→ This is essentially how CrewAI works!
""")

    # Show final output
    print("\n" + "="*60)
    print("FINAL OUTPUT:")
    print("="*60)
    print(result["final_output"][:1500])
    if len(result["final_output"]) > 1500:
        print("...")

    # Save results
    with open("results/hierarchical_results.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\n\nResults saved to results/hierarchical_results.json")

    return result


if __name__ == "__main__":
    demonstrate_hierarchical()