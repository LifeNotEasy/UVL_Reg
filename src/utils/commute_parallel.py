# -*- coding: utf-8 -*-
"""Windows-safe parallel shortest-path calculation for NetworkX graphs.

This module is intended to be imported by a notebook or a normal Python script.
All multiprocessing worker functions are defined at module level, which is
required by the Windows ``spawn`` start method.

Compatible with Python 3.7+.
"""

from __future__ import print_function

import multiprocessing as mp
import os
import shutil
import time
import traceback
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


# Worker-local objects. They are initialized once per process by
# ``_init_worker`` and are not looked up from notebook globals.
_WORKER_GRAPH = None
_WORKER_DESTINATIONS = None
_WORKER_CANDIDATES = None
_WORKER_CUTOFF = None
_WORKER_NODES_NUMBER = None
_WORKER_RANDOM_SEED = None


RESULT_COLUMNS = ["ori_index", "index", "duration"]


def _as_node_list(value):
    """Convert a road_nodes cell to a clean Python list."""
    if value is None:
        return []

    if isinstance(value, (list, tuple, set, np.ndarray, pd.Series)):
        values = list(value)
    else:
        values = [value]

    clean = []
    for item in values:
        try:
            if pd.isna(item):
                continue
        except (TypeError, ValueError):
            pass
        clean.append(item)
    return clean


def return_nodes(row, nodes_number=5, random_seed=None):
    """Return at most ``nodes_number`` road nodes from one dataframe row.

    Sampling is without replacement. This fixes the original code, where
    ``numpy.random.choice`` sampled with replacement by default.
    """
    if nodes_number <= 0:
        raise ValueError("nodes_number must be greater than 0")

    nodes = _as_node_list(row["road_nodes"])
    if len(nodes) <= nodes_number:
        return nodes

    rng = np.random.RandomState(random_seed)
    selected = rng.choice(np.asarray(nodes, dtype=object), nodes_number, replace=False)
    return selected.tolist()


def _validate_input(facility_grid, pop_grid, graph, cutoff, walk_speed):
    if not isinstance(graph, nx.Graph):
        raise TypeError("graph must be a NetworkX graph")
    if cutoff is None or float(cutoff) <= 0:
        raise ValueError("cutoff must be greater than 0")
    if walk_speed is None or float(walk_speed) <= 0:
        raise ValueError("walk_speed must be greater than 0")

    required_facility = {"index", "road_nodes"}
    required_pop = {"index", "road_nodes", "road_distance"}

    missing_facility = required_facility.difference(facility_grid.columns)
    missing_pop = required_pop.difference(pop_grid.columns)

    if missing_facility:
        raise ValueError(
            "facility_grid is missing columns: {}".format(
                ", ".join(sorted(missing_facility))
            )
        )
    if missing_pop:
        raise ValueError(
            "pop_grid is missing columns: {}".format(
                ", ".join(sorted(missing_pop))
            )
        )


def _prepare_destination_grid(pop_grid, walk_speed, road_distance_scale):
    """Explode destination road nodes once in the parent process."""
    destination = pop_grid[["index", "road_nodes", "road_distance"]].copy()
    destination["road_nodes"] = destination["road_nodes"].apply(_as_node_list)
    destination = destination.explode("road_nodes")
    destination = destination.loc[destination["road_nodes"].notna()].copy()

    destination["road_distance"] = pd.to_numeric(
        destination["road_distance"], errors="coerce"
    ).fillna(0.0)
    destination["road_distance"] = (
        destination["road_distance"] * float(road_distance_scale) / float(walk_speed)
    )

    # Keep only the columns needed inside workers and remove exact duplicates.
    destination = destination[["road_nodes", "index", "road_distance"]]
    destination = destination.drop_duplicates().reset_index(drop=True)

    if destination.empty:
        candidates = set()
    else:
        candidates = set(destination["road_nodes"].tolist())

    return destination, candidates


def _init_worker(
    graph,
    destination_grid,
    candidates,
    cutoff,
    nodes_number,
    random_seed,
):
    """Initialize expensive objects once in each spawned process."""
    global _WORKER_GRAPH
    global _WORKER_DESTINATIONS
    global _WORKER_CANDIDATES
    global _WORKER_CUTOFF
    global _WORKER_NODES_NUMBER
    global _WORKER_RANDOM_SEED

    _WORKER_GRAPH = graph
    _WORKER_DESTINATIONS = destination_grid
    _WORKER_CANDIDATES = candidates
    _WORKER_CUTOFF = float(cutoff)
    _WORKER_NODES_NUMBER = int(nodes_number)
    _WORKER_RANDOM_SEED = int(random_seed)


def _sample_source_nodes(nodes, task_id, row_number):
    nodes = _as_node_list(nodes)
    if len(nodes) <= _WORKER_NODES_NUMBER:
        return nodes

    seed = _WORKER_RANDOM_SEED + int(task_id) * 1000003 + int(row_number)
    rng = np.random.RandomState(seed % (2 ** 32 - 1))
    selected = rng.choice(
        np.asarray(nodes, dtype=object),
        _WORKER_NODES_NUMBER,
        replace=False,
    )
    return selected.tolist()


def _commuting_worker(task):
    """Calculate one facility chunk and write one CSV part.

    Parameters
    ----------
    task : tuple
        ``(task_id, facility_chunk, output_file)``.
    """
    task_id, target_oris, output_file = task
    output_file = str(output_file)

    if _WORKER_GRAPH is None:
        raise RuntimeError("Worker was not initialized correctly")

    print(
        "[worker pid={}] task {} started: {} facilities".format(
            os.getpid(), task_id, len(target_oris)
        ),
        flush=True,
    )

    values = []
    missing_source_nodes = 0
    processed_source_nodes = 0

    try:
        for row_number, (_, row) in enumerate(target_oris.iterrows()):
            row_index = row["index"]
            source_nodes = _sample_source_nodes(
                row["road_nodes"], task_id=task_id, row_number=row_number
            )

            for source_node in source_nodes:
                if source_node not in _WORKER_GRAPH:
                    missing_source_nodes += 1
                    continue

                processed_source_nodes += 1
                distance_dict = nx.single_source_dijkstra_path_length(
                    _WORKER_GRAPH,
                    source=source_node,
                    weight="duration",
                    cutoff=_WORKER_CUTOFF,
                )

                # Iterate over the smaller side when possible.
                if len(distance_dict) <= len(_WORKER_CANDIDATES):
                    reachable_candidates = (
                        node for node in distance_dict if node in _WORKER_CANDIDATES
                    )
                else:
                    reachable_candidates = (
                        node for node in _WORKER_CANDIDATES if node in distance_dict
                    )

                for destination_node in reachable_candidates:
                    values.append(
                        (
                            row_index,
                            float(distance_dict[destination_node]),
                            destination_node,
                        )
                    )

        if values:
            duration = pd.DataFrame(
                values, columns=["ori_index", "duration", "des_node"]
            )
            duration = duration.merge(
                _WORKER_DESTINATIONS,
                left_on="des_node",
                right_on="road_nodes",
                how="inner",
            )
            duration["duration"] = (
                duration["duration"] + duration["road_distance"]
            )
            duration = (
                duration[RESULT_COLUMNS]
                .groupby(["ori_index", "index"], as_index=False)["duration"]
                .mean()
            )
        else:
            duration = pd.DataFrame(columns=RESULT_COLUMNS)

        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        duration.to_csv(output_file, index=False)

        result = {
            "task_id": int(task_id),
            "output_file": output_file,
            "rows": int(len(duration)),
            "processed_source_nodes": int(processed_source_nodes),
            "missing_source_nodes": int(missing_source_nodes),
        }

        print(
            "[worker pid={}] task {} finished: {} rows".format(
                os.getpid(), task_id, len(duration)
            ),
            flush=True,
        )
        return result

    except Exception as exc:
        error_text = traceback.format_exc()
        raise RuntimeError(
            "Task {} failed while writing {}:\n{}".format(
                task_id, output_file, error_text
            )
        ) from exc


def _make_tasks(facility_grid, run_dir, tag, n_jobs, chunks_per_worker):
    n_facilities = len(facility_grid)
    if n_facilities == 0:
        return []

    requested_chunks = max(1, int(n_jobs) * int(chunks_per_worker))
    n_chunks = min(n_facilities, requested_chunks)
    index_chunks = np.array_split(np.arange(n_facilities), n_chunks)

    tasks = []
    for task_id, indices in enumerate(index_chunks):
        if len(indices) == 0:
            continue
        chunk = facility_grid.iloc[indices].copy()
        output_file = run_dir / "part_{:04d}_{}.csv".format(task_id, tag)
        tasks.append((task_id, chunk, str(output_file)))
    return tasks


def get_duration(
    facility_grid,
    pop_grid,
    graph,
    cutoff,
    city="city",
    tag="grid",
    output_dir="../../data_greenspace/temp_output",
    n_jobs=2,
    chunks_per_worker=2,
    nodes_number=5,
    walk_speed=1.0,
    road_distance_scale=100000.0,
    random_seed=20260727,
    start_method=None,
    keep_part_files=False,
    verbose=True,
):
    """Calculate facility-to-population travel times safely on Windows.

    Notes
    -----
    * On Windows, the start method is forced to ``spawn``.
    * ``n_jobs=1`` provides a serial debugging mode using the same worker code.
    * Worker exceptions are propagated to the caller instead of being hidden.
    * Part files are isolated in a unique run directory, so historical files
      cannot be mixed into a new result.
    """
    facility_grid = facility_grid.copy().reset_index(drop=True)
    pop_grid = pop_grid.copy().reset_index(drop=True)

    _validate_input(facility_grid, pop_grid, graph, cutoff, walk_speed)

    if int(n_jobs) < 1:
        raise ValueError("n_jobs must be at least 1")
    if int(chunks_per_worker) < 1:
        raise ValueError("chunks_per_worker must be at least 1")
    if int(nodes_number) < 1:
        raise ValueError("nodes_number must be at least 1")

    if facility_grid.empty or pop_grid.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    n_jobs = min(int(n_jobs), len(facility_grid), max(1, mp.cpu_count()))
    destination_grid, candidates = _prepare_destination_grid(
        pop_grid=pop_grid,
        walk_speed=walk_speed,
        road_distance_scale=road_distance_scale,
    )

    if destination_grid.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    safe_city = str(city).replace(" ", "_")
    safe_tag = str(tag).replace(" ", "_")
    run_name = "{}_{}_pid{}_{}".format(
        safe_city,
        safe_tag,
        os.getpid(),
        int(time.time() * 1000),
    )
    run_dir = Path(output_dir).expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    tasks = _make_tasks(
        facility_grid=facility_grid,
        run_dir=run_dir,
        tag=safe_tag,
        n_jobs=n_jobs,
        chunks_per_worker=chunks_per_worker,
    )

    if verbose:
        largest_chunk = max(len(task[1]) for task in tasks)
        print(
            "Start commuting calculation: facilities={}, destinations={}, "
            "workers={}, tasks={}, largest task={}".format(
                len(facility_grid), len(pop_grid), n_jobs, len(tasks), largest_chunk
            ),
            flush=True,
        )
        print("Temporary run directory: {}".format(run_dir), flush=True)

    initializer_args = (
        graph,
        destination_grid,
        candidates,
        cutoff,
        nodes_number,
        random_seed,
    )

    task_results = []
    try:
        if n_jobs == 1:
            _init_worker(*initializer_args)
            for task in tasks:
                task_results.append(_commuting_worker(task))
        else:
            if start_method is None:
                start_method = "spawn" if os.name == "nt" else mp.get_start_method()
            context = mp.get_context(start_method)

            with context.Pool(
                processes=n_jobs,
                initializer=_init_worker,
                initargs=initializer_args,
            ) as pool:
                # Iteration over imap_unordered calls result.get() internally,
                # so worker exceptions are raised immediately in the parent.
                for completed, result in enumerate(
                    pool.imap_unordered(_commuting_worker, tasks, chunksize=1),
                    start=1,
                ):
                    task_results.append(result)
                    if verbose:
                        print(
                            "Completed {}/{} tasks; latest task={}, rows={}".format(
                                completed,
                                len(tasks),
                                result["task_id"],
                                result["rows"],
                            ),
                            flush=True,
                        )

        task_results.sort(key=lambda item: item["task_id"])
        frames = []
        for result in task_results:
            part = pd.read_csv(result["output_file"])
            if not part.empty:
                frames.append(part)

        if frames:
            duration_df = pd.concat(frames, ignore_index=True)
            duration_df = duration_df[RESULT_COLUMNS]
        else:
            duration_df = pd.DataFrame(columns=RESULT_COLUMNS)

        if verbose:
            missing_nodes = sum(item["missing_source_nodes"] for item in task_results)
            processed_nodes = sum(
                item["processed_source_nodes"] for item in task_results
            )
            print(
                "Finished: {} result rows, {} source nodes processed, "
                "{} source nodes missing from graph.".format(
                    len(duration_df), processed_nodes, missing_nodes
                ),
                flush=True,
            )

        return duration_df

    finally:
        if not keep_part_files and run_dir.exists():
            shutil.rmtree(str(run_dir), ignore_errors=True)
