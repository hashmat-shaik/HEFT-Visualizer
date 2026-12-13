import math
from bisect import insort
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import networkx as nx
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

# =====================================================================
# 0. Limits and numeric tolerances
# =====================================================================

MAX_TASKS = 60
MAX_PROCESSORS = 16
MAX_EDGES = 1500

RANK_DECIMALS = 9   # ranks are rounded to this many decimals before sorting,
                    # so floating-point noise (79.99999999999999 vs 80.0)
                    # cannot change the priority order
TIE_TOL = 1e-9      # values closer than this are treated as exact ties

Finite = Annotated[float, Field(allow_inf_nan=False)]


def _bad(message: str) -> None:
    raise HTTPException(status_code=400, detail=message)


# =====================================================================
# 1. Core Scheduling Data Structures
# =====================================================================

@dataclass(order=True)
class ScheduleTask:
    start_time: float
    end_time: float
    task_id: int


class ProcessorManager:
    def __init__(self, processors: int):
        self.processes: dict[int, list[ScheduleTask]] = {
            p: [] for p in range(processors)
        }

    def free_at(self, processor: int) -> float:
        """Time at which the processor finishes its last scheduled task."""
        tasks = self.processes[processor]
        return tasks[-1].end_time if tasks else 0.0

    def earliest_start_time(
        self, processor: int, ready_time: float, duration: float
    ) -> tuple[float, float, bool]:
        """
        Finds the earliest feasible slot for a task on `processor` using
        insertion-based scheduling.
        Returns: (start_time, end_time, used_insertion_gap)
        """
        tasks = self.processes[processor]
        actual_start = max(0.0, ready_time)

        if not tasks:
            return actual_start, actual_start + duration, False

        # Idle gap before the first scheduled task
        if actual_start + duration <= tasks[0].start_time:
            return actual_start, actual_start + duration, True

        # Idle gaps between consecutive scheduled tasks
        for i in range(len(tasks) - 1):
            gap_start = tasks[i].end_time
            gap_end = tasks[i + 1].start_time

            candidate_start = max(gap_start, ready_time)
            if candidate_start + duration <= gap_end:
                return candidate_start, candidate_start + duration, True

        # Otherwise append after the last task
        actual_start = max(tasks[-1].end_time, ready_time)
        return actual_start, actual_start + duration, False

    def assign(
        self, processor: int, start_time: float, end_time: float, task_id: int
    ) -> None:
        insort(
            self.processes[processor],
            ScheduleTask(start_time, end_time, task_id),
        )


# =====================================================================
# 2. Cost Matrix Generation & Instrumented HEFT Algorithms
# =====================================================================

def generate_process_time_matrix(
    processor_speed: np.ndarray,
    num_tasks: int,
    workload_range: tuple[float, float] = (50.0, 200.0),
    noise_range: tuple[float, float] = (0.9, 1.1),
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    num_processors = len(processor_speed)
    base_workloads = rng.uniform(
        workload_range[0], workload_range[1], size=num_tasks
    )
    computation_matrix = (
        base_workloads[np.newaxis, :] / processor_speed[:, np.newaxis]
    )
    noise_matrix = rng.uniform(
        noise_range[0], noise_range[1], size=(num_processors, num_tasks)
    )

    cost_matrix = np.round(computation_matrix * noise_matrix)
    cost_matrix = np.maximum(cost_matrix, 1.0)  # never produce a zero cost
    return cost_matrix.astype(np.float64)


def calculate_uprank_with_trace(
    G: nx.DiGraph,
    node_to_idx: dict[int, int],
    process_time_matrix: np.ndarray,
) -> tuple[dict[int, float], dict[int, dict[str, Any]]]:
    """
    Computes upward ranks and records per-node successor breakdowns
    so the UI can highlight the critical successor(s).

    rank_u(n) = mean_cost(n) + max over successors s of (c(n,s) + rank_u(s))
    Exit nodes have rank_u = mean_cost.
    """
    rank_u: dict[int, float] = {}
    uprank_traces: dict[int, dict[str, Any]] = {}
    mean_costs = np.mean(process_time_matrix, axis=0)

    for node in reversed(list(nx.topological_sort(G))):
        idx = node_to_idx[node]
        w_i = float(mean_costs[idx])
        successors = sorted(G.successors(node))

        if not successors:
            rank_u[node] = w_i
            uprank_traces[node] = {
                "mean_cost": round(w_i, 4),
                "rank_u": round(w_i, 4),
                "critical_successor": None,
                "critical_successors": [],
                "successors": [],
            }
            continue

        raw: list[tuple[int, float, float, float]] = []
        for succ in successors:
            edge_weight = float(G[node][succ]["weight"])
            succ_rank = rank_u[succ]
            raw.append((succ, edge_weight, succ_rank, edge_weight + succ_rank))

        # Compare unrounded values; only genuine ties are highlighted.
        max_factor = max(total for *_, total in raw)
        winning_succs = [
            s for s, _, _, total in raw if abs(total - max_factor) <= TIE_TOL
        ]
        successor_details = [
            {
                "id": s,
                "edge_weight": round(ew, 4),
                "succ_rank": round(sr, 4),
                "total": round(total, 4),
            }
            for s, ew, sr, total in raw
        ]

        node_rank = w_i + max_factor
        rank_u[node] = node_rank
        uprank_traces[node] = {
            "mean_cost": round(w_i, 4),
            "rank_u": round(node_rank, 4),
            "critical_successor": winning_succs[0],
            "critical_successors": winning_succs,
            "successors": successor_details,
        }

    return rank_u, uprank_traces


def _validate_inputs(
    nodes: list[int],
    edges: list[dict[str, Any]],
    processor_speed: list[float],
    cost_matrix: list[list[float]],
) -> np.ndarray:
    """Raises HTTP 400 for any invalid input; returns the cost matrix."""
    num_tasks = len(nodes)
    num_processors = len(processor_speed)

    if num_tasks == 0 or num_processors == 0:
        _bad("Simulation requires at least 1 task node and 1 processor.")
    if num_tasks > MAX_TASKS:
        _bad(f"At most {MAX_TASKS} nodes are supported (got {num_tasks}).")
    if num_processors > MAX_PROCESSORS:
        _bad(
            f"At most {MAX_PROCESSORS} processors are supported "
            f"(got {num_processors})."
        )
    if len(set(nodes)) != num_tasks:
        _bad("Node IDs must be unique.")
    if len(edges) > MAX_EDGES:
        _bad(f"At most {MAX_EDGES} edges are supported.")

    for i, speed in enumerate(processor_speed):
        if not math.isfinite(speed) or speed <= 0:
            _bad(f"Processor P{i + 1} speed must be a positive number.")

    if len(cost_matrix) != num_processors or any(
        len(row) != num_tasks for row in cost_matrix
    ):
        _bad(
            "Cost matrix shape does not match "
            f"({num_processors} processors, {num_tasks} tasks)."
        )

    matrix = np.array(cost_matrix, dtype=np.float64)
    if not np.all(np.isfinite(matrix)):
        _bad("Cost matrix contains a value that is not a finite number.")
    if np.any(matrix < 0):
        _bad("Cost matrix cannot contain negative execution times.")
    return matrix


def run_heft_simulation(
    nodes: list[int],
    edges: list[dict[str, Any]],
    processor_speed: list[float],
    cost_matrix: list[list[float]],
) -> dict[str, Any]:
    """
    Executes the full HEFT scheduling pipeline on user-supplied or edited data
    and returns complete node-level traces for both Upward Rank and EFT views.

    Model assumptions (as in the original HEFT paper's worked example):
      * communication cost between two DIFFERENT processors = edge weight;
      * communication cost on the SAME processor = 0;
      * insertion-based processor policy;
      * ties on rank -> lower node id first; ties on EFT -> lower processor.
    """
    matrix = _validate_inputs(nodes, edges, processor_speed, cost_matrix)

    sorted_nodes = sorted(nodes)
    node_set = set(sorted_nodes)
    node_to_idx = {node_id: idx for idx, node_id in enumerate(sorted_nodes)}
    num_tasks = len(sorted_nodes)
    num_processors = len(processor_speed)

    G = nx.DiGraph()
    G.add_nodes_from(sorted_nodes)
    seen_edges: set[tuple[int, int]] = set()

    for edge in edges:
        u, v, w = int(edge["source"]), int(edge["target"]), float(edge["weight"])
        if u not in node_set or v not in node_set:
            _bad(f"Edge ({u} -> {v}) references a non-existent node.")
        if u == v:
            _bad(f"Self-loop ({u} -> {v}) is not allowed in a DAG.")
        if (u, v) in seen_edges:
            _bad(f"Duplicate edge ({u} -> {v}) is not allowed.")
        if not math.isfinite(w) or w < 0:
            _bad(f"Edge ({u} -> {v}) must have a finite, non-negative weight.")
        seen_edges.add((u, v))
        G.add_edge(u, v, weight=w)

    # Cycle check: report the cycle so the UI can show it.
    if not nx.is_directed_acyclic_graph(G):
        cycle = [[int(a), int(b)] for a, b in nx.find_cycle(G)]
        raise HTTPException(
            status_code=400,
            detail={
                "message": "The graph contains a cycle, so it is not a DAG.",
                "cycle": cycle,
            },
        )

    # Phase 1: Upward Rank Calculation
    rank_u, uprank_traces = calculate_uprank_with_trace(G, node_to_idx, matrix)

    # Sort descending by rank, ties broken by node id. Ranks are rounded first
    # so floating-point noise cannot decide the order.
    order_of_execution = sorted(
        sorted_nodes, key=lambda n: (-round(rank_u[n], RANK_DECIMALS), n)
    )

    # Phase 2: Processor Selection (EFT with Insertion-Based Policy)
    processor_manager = ProcessorManager(num_processors)
    actual_start_time: dict[int, float] = {}
    actual_finish_time: dict[int, float] = {}
    processor_assigned: dict[int, int] = {}
    eft_traces: dict[int, dict[str, Any]] = {}

    for node in order_of_execution:
        task_idx = node_to_idx[node]
        best_processor = -1
        best_ast = 0.0
        best_aft = float("inf")
        best_bottlenecks: list[int] = []
        processor_evaluations: list[dict[str, Any]] = []

        predecessors = sorted(G.predecessors(node))

        for p in range(num_processors):
            bottleneck_preds: list[int] = []
            pred_details: list[dict[str, Any]] = []

            if not predecessors:
                data_ready_time = 0.0
            else:
                arrivals: list[tuple[int, float, float, bool, float]] = []
                for pred in predecessors:
                    same_proc = processor_assigned[pred] == p
                    comm_cost = (
                        0.0 if same_proc else float(G[pred][node]["weight"])
                    )
                    pred_aft = actual_finish_time[pred]
                    arrivals.append(
                        (pred, pred_aft, comm_cost, same_proc, pred_aft + comm_cost)
                    )
                    pred_details.append(
                        {
                            "pred": pred,
                            "pred_processor": processor_assigned[pred],
                            "aft": round(pred_aft, 4),
                            "comm_cost": round(comm_cost, 4),
                            "same_processor": same_proc,
                            "arrival": round(pred_aft + comm_cost, 4),
                        }
                    )

                data_ready_time = max(a[4] for a in arrivals)
                bottleneck_preds = [
                    a[0]
                    for a in arrivals
                    if abs(a[4] - data_ready_time) <= TIE_TOL
                ]

            task_duration = float(matrix[p, task_idx])
            est, eft, used_gap = processor_manager.earliest_start_time(
                p, data_ready_time, task_duration
            )

            processor_evaluations.append(
                {
                    "processor": p,
                    "execution_cost": round(task_duration, 4),
                    "data_ready_time": round(data_ready_time, 4),
                    "proc_free_at": round(processor_manager.free_at(p), 4),
                    "bottleneck_pred": bottleneck_preds[0] if bottleneck_preds else None,
                    "bottleneck_preds": bottleneck_preds,
                    "est": round(est, 4),
                    "eft": round(eft, 4),
                    "used_gap": used_gap,
                    "pred_details": pred_details,
                }
            )

            # Strictly better by more than the tolerance; on ties the
            # lowest-numbered processor wins (deterministic).
            if eft < best_aft - TIE_TOL:
                best_processor = p
                best_ast = est
                best_aft = eft
                best_bottlenecks = bottleneck_preds

        tied_processors = [
            ev["processor"]
            for ev in processor_evaluations
            if abs(ev["eft"] - round(best_aft, 4)) <= 1e-4
        ]

        processor_manager.assign(best_processor, best_ast, best_aft, node)
        actual_start_time[node] = best_ast
        actual_finish_time[node] = best_aft
        processor_assigned[node] = best_processor

        eft_traces[node] = {
            "assigned_processor": best_processor,
            "ast": round(best_ast, 4),
            "aft": round(best_aft, 4),
            "bottleneck_predecessor": best_bottlenecks[0] if best_bottlenecks else None,
            "bottleneck_predecessors": best_bottlenecks,
            "tied_processors": tied_processors,
            "processor_evaluations": processor_evaluations,
        }

    makespan = max(actual_finish_time.values())
    schedules = {
        str(p): [
            {
                "task_id": t.task_id,
                "start_time": round(t.start_time, 4),
                "end_time": round(t.end_time, 4),
                "duration": round(t.end_time - t.start_time, 4),
            }
            for t in tasks
        ]
        for p, tasks in processor_manager.processes.items()
    }

    nodes_payload = {
        str(node): {
            "id": node,
            "matrix_col": node_to_idx[node],
            "predecessors": sorted(G.predecessors(node)),
            "successors": sorted(G.successors(node)),
            "uprank": uprank_traces[node],
            "eft": eft_traces[node],
        }
        for node in sorted_nodes
    }

    return {
        "makespan": round(makespan, 4),
        "priority_order": order_of_execution,
        "node_order": sorted_nodes,
        "processor_speed": processor_speed,
        "cost_matrix": matrix.tolist(),
        "schedules": schedules,
        "nodes": nodes_payload,
    }


# =====================================================================
# 3. FastAPI Application & Pydantic Request Schemas
# =====================================================================

app = FastAPI(title="HEFT Interactive Simulator API")
# No CORS middleware: the page is served by this same app (same origin),
# so cross-origin access is not needed. Add it back only for a separate
# front-end, and then list that exact origin (never "*" with credentials).


@app.exception_handler(Exception)
async def unexpected_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": "Unexpected server error. See the server console."},
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    # Return only location + message. The default handler echoes the bad
    # input back, which crashes the response when that input is NaN.
    errors = [
        {"loc": [str(x) for x in e.get("loc", [])], "msg": str(e.get("msg", ""))}
        for e in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


class EdgeInput(BaseModel):
    source: int
    target: int
    weight: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


class GenerateMatrixRequest(BaseModel):
    processor_speed: list[Finite] = Field(min_length=1)
    num_tasks: int = Field(ge=1)
    workload_range: tuple[Finite, Finite] = (50.0, 200.0)
    noise_range: tuple[Finite, Finite] = (0.9, 1.1)
    seed: int | None = None


class SimulationRequest(BaseModel):
    nodes: list[int]
    edges: list[EdgeInput]
    processor_speed: list[Finite]
    cost_matrix: list[list[Finite]]


@app.get("/")
def serve_ui():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/default-scenario")
def get_default_scenario() -> dict[str, Any]:
    """Default 5-node DAG and generated matrix for the initial page load."""
    nodes = [0, 1, 2, 3, 4]
    edges = [
        {"source": 0, "target": 1, "weight": 2.0},
        {"source": 0, "target": 2, "weight": 5.0},
        {"source": 1, "target": 2, "weight": 4.0},
        {"source": 2, "target": 3, "weight": 3.0},
        {"source": 2, "target": 4, "weight": 7.0},
        {"source": 3, "target": 4, "weight": 4.0},
    ]
    processor_speed = [1.0, 1.05]
    matrix = generate_process_time_matrix(
        np.array(processor_speed, dtype=np.float64),
        len(nodes),
        seed=42,
    ).tolist()

    result = run_heft_simulation(nodes, edges, processor_speed, matrix)
    return {
        "graph": {"nodes": nodes, "edges": edges},
        "simulation": result,
    }


@app.post("/api/generate-matrix")
def api_generate_matrix(req: GenerateMatrixRequest) -> dict[str, Any]:
    """Generates a fresh Computation Cost Matrix (all values >= 1)."""
    if req.num_tasks > MAX_TASKS:
        _bad(f"At most {MAX_TASKS} nodes are supported.")
    if len(req.processor_speed) > MAX_PROCESSORS:
        _bad(f"At most {MAX_PROCESSORS} processors are supported.")
    if any(s <= 0 for s in req.processor_speed):
        _bad("All processor speeds must be positive.")
    lo, hi = req.workload_range
    if not (0 < lo <= hi):
        _bad("workload_range must satisfy 0 < low <= high.")
    nlo, nhi = req.noise_range
    if not (0 < nlo <= nhi):
        _bad("noise_range must satisfy 0 < low <= high.")

    matrix = generate_process_time_matrix(
        processor_speed=np.array(req.processor_speed, dtype=np.float64),
        num_tasks=req.num_tasks,
        workload_range=(lo, hi),
        noise_range=(nlo, nhi),
        seed=req.seed,
    )
    return {"cost_matrix": matrix.tolist()}


@app.post("/api/simulate")
def api_simulate(req: SimulationRequest) -> dict[str, Any]:
    """Runs HEFT using the user's current DAG topology and cost matrix."""
    edges_dicts = [e.model_dump() for e in req.edges]
    return run_heft_simulation(
        nodes=req.nodes,
        edges=edges_dicts,
        processor_speed=req.processor_speed,
        cost_matrix=req.cost_matrix,
    )


if __name__ == "__main__":
    uvicorn.run(f"{Path(__file__).stem}:app", host="127.0.0.1", port=8000, reload=True)
