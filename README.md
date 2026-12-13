# HEFT Visualizer

While I was learning Edge-Cloud Systems out of interest. I came across Heterogeneous Earliest Finish Time (HEFT) Algorithm
which is a classic list-scheduling algorithm for placing the tasks of a DAG on processors of different speeds.


In my attempts to understand the algorithm, I have gone through different walkthrough calculation examples on youtube and GPTs.
They have helped me how the algorithm works, but none gave me the sense of how nuts and bolts worked.
In my attempt to build an simulator to enhance my learning, I decided to extend this project to help anyone in the future try to visualize, play
and understand the algorithm better!

Here's a simple tutorial video on how to use the program:
[![HEFT Visualizer Demo](https://img.youtube.com/vi/VIDEO_ID/maxresdefault.jpg)](https://youtu.be/krtBJIYz_jQ)


An interactive playground for **HEFT** (Heterogeneous Earliest Finish Time),  Build a task graph, set communication and computation
costs, and click through every step of the algorithm to see *why* each task
ended up where it did.

<!-- TODO: add a screenshot or short screen recording at docs/screenshot.png,
     then uncomment the next line -->
<!-- ![HEFT Visualizer](docs/screenshot.png) -->

> This is a teaching and visualisation tool for an existing algorithm
> (Topcuoglu, Hariri and Wu, IEEE TPDS, 2002). It is not a new research result.

## What it shows

- **Construction view:** add or remove nodes, edges and processors; edit edge
  communication costs and the per-processor cost matrix.
- **Upward-rank view:** click a node to see rank_u = mean cost + max over
  successors (edge cost + successor rank). The successor that gives the maximum
  is drawn in red, the others in black, and the rest of the graph is dimmed.
- **Execution view:** click a node to see, for every processor, when the data
  arrives (Ready), when the processor is free (Free), the earliest start (EST),
  the cost, and the earliest finish time (EFT). The chosen processor and the
  bottleneck predecessor are highlighted. A "gap" marker shows when the
  insertion-based policy placed the task in an idle slot.
- **Gantt chart, priority list and makespan** for the final schedule.

## Run it

```
pip install -r requirements.txt
python newHEFTSim.py
```

Open http://127.0.0.1:8000 in a browser. (Opening `index.html` directly will
not work; the page talks to the server.)

## Test it

```
pytest -q
```

The tests include the paper's 10-task, 3-processor worked example (makespan 80,
rank values checked), cycle and bad-input rejection, tie-breaking, gap
insertion, and graphs with several entry nodes.

## Model assumptions

- Communication cost between two *different* processors equals the edge weight;
  on the same processor it is 0 (as in the paper's worked example).
- rank_u(n) = mean computation cost of n + max over successors s of
  (edge weight(n, s) + rank_u(s)). Exit nodes have rank_u = mean cost.
- Insertion-based policy: a task may fill an idle gap on a processor.
- Ties: equal ranks go to the lower node id; equal EFTs go to the
  lower-numbered processor. Ranks are rounded to 9 decimals before sorting so
  floating-point noise cannot change the order.
- Processor "speed" only seeds default costs for new nodes/processors and the
  Randomize button. The scheduler uses only the cost matrix.

## Limits and validation

Up to 60 nodes, 16 processors and 1500 edges. Costs must be finite and >= 0.
Graphs with cycles, duplicate edges, self-loops and unknown nodes are rejected
with a readable message (a cycle is reported with the offending edges).

## Project layout

```
heft-visualizer/
  newHEFTSim.py     HEFT engine + FastAPI server
  index.html        front end (Cytoscape.js graph, Gantt chart, step views)
  test_heft.py      automated tests
  requirements.txt
```

## Authorship and AI assistance

- **Written by me:** the HEFT scheduling logic (upward ranks, processor
  selection with insertion-based EFT) and the decision about what to visualise.
- **Written with AI assistance (Claude):** the FastAPI wrapper, the front-end
  page, and later a review pass that added input validation, error handling and
  the automated tests.
- I tested the engine against the worked example in the HEFT paper and I can
  explain how each part works. If you find a bug, please open an issue.

## Reference

H. Topcuoglu, S. Hariri and M.-Y. Wu, "Performance-effective and low-complexity
task scheduling for heterogeneous computing," IEEE Transactions on Parallel and
Distributed Systems, 13(3), 2002.
