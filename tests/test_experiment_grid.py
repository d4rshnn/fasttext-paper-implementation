import json
from pathlib import Path

from experiments.run_optimization import build_grid, experiment_id


def test_optimization_grid_covers_requested_values_without_duplicates():
    root = Path(__file__).resolve().parents[1]
    grid = json.loads((root / "configs" / "optimization_grid.json").read_text())
    configs = build_grid(grid)
    assert len(configs) == 24
    assert {config["embedding_dim"] for config in configs} == {10, 25, 50, 100}
    assert {config["learning_rate"] for config in configs} == {0.01, 0.05, 0.1, 0.25, 0.5}
    assert {config["epochs"] for config in configs} == {5, 10, 15}
    ids = [experiment_id(config, grid["experiment_prefix"]) for config in configs]
    assert len(ids) == len(set(ids))
    assert {config["max_n"] for config in configs} == {1, 2}

