from pathlib import Path

from pinc.experiments.run_protein_holdout import main


def test_cli_smoke_records_unavailable_dataset(tmp_path: Path):
    out = tmp_path / "results"
    code = main([
        "--datasets",
        "DefinitelyMissingDataset",
        "--seeds",
        "0",
        "--holdout_ratios",
        "0.1",
        "--feature_modes",
        "raw",
        "--models",
        "pinc",
        "--output_dir",
        str(out),
    ])
    assert code == 0
    assert (out / "raw" / "protein_holdout_results.csv").exists()
