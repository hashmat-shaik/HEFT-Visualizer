"""Run with:  pytest -q   (from the folder containing newHEFTSim.py)"""
import pytest
from fastapi.testclient import TestClient

from newHEFTSim import ProcessorManager, app, run_heft_simulation

client = TestClient(app, raise_server_exceptions=False)

# Worked example from Topcuoglu, Hariri and Wu (2002); typed from memory,
# verify against the paper. Tasks 1..10, three processors.
COST = {1: (14, 16, 9), 2: (13, 19, 18), 3: (11, 13, 19), 4: (13, 8, 17),
        5: (12, 13, 10), 6: (13, 16, 9), 7: (7, 15, 11), 8: (5, 11, 14),
        9: (18, 12, 20), 10: (21, 7, 16)}
EDGES = [(1, 2, 18), (1, 3, 12), (1, 4, 9), (1, 5, 11), (1, 6, 14),
         (2, 8, 19), (2, 9, 16), (3, 7, 23), (4, 8, 27), (4, 9, 23),
         (5, 9, 13), (6, 8, 15), (7, 10, 17), (8, 10, 11), (9, 10, 13)]
NODES = list(range(1, 11))
MATRIX = [[COST[n][p] for n in NODES] for p in range(3)]
EDGE_DICTS = [{"source": a, "target": b, "weight": w} for a, b, w in EDGES]


def paper_example():
    return run_heft_simulation(NODES, EDGE_DICTS, [1, 1, 1], MATRIX)


def test_paper_example_makespan_and_ranks():
    r = paper_example()
    assert r["makespan"] == pytest.approx(80.0)
    expected = {1: 108.0, 2: 77.0, 3: 80.0, 4: 80.0, 5: 69.0, 6: 63.3333,
                7: 42.6667, 8: 35.6667, 9: 44.3333, 10: 14.6667}
    for n, rank in expected.items():
        assert r["nodes"][str(n)]["uprank"]["rank_u"] == pytest.approx(rank, abs=1e-3)


def test_tie_is_broken_by_node_id_not_float_noise():
    order = paper_example()["priority_order"]
    assert order.index(3) < order.index(4)  # both have rank 80


def test_no_overlap_on_any_processor():
    r = paper_example()
    for tasks in r["schedules"].values():
        for a, b in zip(tasks, tasks[1:]):
            assert a["end_time"] <= b["start_time"] + 1e-9


def test_precedence_respected():
    r = paper_example()
    for a, b, _ in EDGES:
        assert r["nodes"][str(a)]["eft"]["aft"] <= r["nodes"][str(b)]["eft"]["ast"] + 1e-9


def test_single_node_single_processor():
    r = run_heft_simulation([0], [], [1.0], [[7.0]])
    assert r["makespan"] == 7.0


def test_two_entries_and_disconnected_node():
    r = run_heft_simulation(
        [0, 1, 2, 3],
        [{"source": 0, "target": 2, "weight": 4}, {"source": 1, "target": 2, "weight": 2}],
        [1, 1], [[3, 4, 5, 6], [4, 3, 5, 2]])
    assert r["makespan"] > 0 and len(r["priority_order"]) == 4


def test_gap_insertion():
    pm = ProcessorManager(1)
    pm.assign(0, 0, 10, 0)
    pm.assign(0, 30, 40, 1)
    assert pm.earliest_start_time(0, 5, 10) == (10, 20, True)    # fits the gap
    assert pm.earliest_start_time(0, 5, 25) == (40, 65, False)   # too long


def body(**kw):
    base = dict(nodes=[0, 1], edges=[], processor_speed=[1], cost_matrix=[[5, 5]])
    base.update(kw)
    return base


def test_cycle_returns_400_with_cycle():
    r = client.post("/api/simulate", json=body(edges=[
        {"source": 0, "target": 1, "weight": 1}, {"source": 1, "target": 0, "weight": 1}]))
    assert r.status_code == 400
    assert "cycle" in r.json()["detail"] and r.json()["detail"]["cycle"]


@pytest.mark.parametrize("payload", [
    body(nodes=[0, 0], cost_matrix=[[5, 5]]),                    # duplicate ids
    body(cost_matrix=[[-5, 5]]),                                  # negative cost
    body(processor_speed=[-1]),                                   # negative speed
    body(cost_matrix=[[5]]),                                      # wrong shape
    body(edges=[{"source": 0, "target": 9, "weight": 1}]),        # missing node
    body(edges=[{"source": 0, "target": 0, "weight": 1}]),        # self loop
    body(edges=[{"source": 0, "target": 1, "weight": 1}] * 2),    # duplicate edge
    body(nodes=list(range(61)), cost_matrix=[[1] * 61]),          # too many nodes
])
def test_bad_input_returns_400(payload):
    assert client.post("/api/simulate", json=payload).status_code == 400


def test_negative_weight_and_float_id_are_422():
    assert client.post("/api/simulate", json=body(
        edges=[{"source": 0, "target": 1, "weight": -3}])).status_code == 422
    assert client.post("/api/simulate", json=body(
        edges=[{"source": 0, "target": 1.5, "weight": 3}])).status_code == 422


def test_nan_cost_rejected():
    r = client.post("/api/simulate",
                    content='{"nodes":[0,1],"edges":[],"processor_speed":[1],"cost_matrix":[[NaN,5]]}',
                    headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 422)


def test_generate_matrix_validation():
    ok = client.post("/api/generate-matrix", json=dict(processor_speed=[1, 2], num_tasks=3))
    assert ok.status_code == 200
    assert all(v >= 1 for row in ok.json()["cost_matrix"] for v in row)
    bad1 = client.post("/api/generate-matrix", json=dict(
        processor_speed=[1], num_tasks=3, workload_range=[200, 50]))
    bad2 = client.post("/api/generate-matrix", json=dict(
        processor_speed=[1], num_tasks=3, noise_range=[-1, 1]))
    assert bad1.status_code == 400 and bad2.status_code == 400


def test_default_scenario_loads():
    r = client.get("/api/default-scenario")
    assert r.status_code == 200 and r.json()["simulation"]["makespan"] > 0
