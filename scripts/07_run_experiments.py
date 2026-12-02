
"""Execute and track the complete factorial experiment matrix."""

import itertools
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs/experiment.yaml"
TRAIN_SCRIPT = ROOT / "scripts/06_train_experiment.py"

METRICS_DIR = ROOT / "results/metrics"
HISTORY_DIR = ROOT / "results/training_history"
PREDICTIONS_DIR = ROOT / "results/predictions"
CHECKPOINT_DIR = ROOT / "models/checkpoints"

LOG_DIR = ROOT / "logs/experiments"
OUTPUT_DIR = ROOT / "results/experiment_execution"


def make_run_id(architecture, window, dropout, seed):
    """Generate a unique experiment identifier."""

    return (
        f"{architecture.lower()}"
        f"_w{window}"
        f"_d{int(round(dropout * 100)):02d}"
        f"_s{seed}"
    )


def validate_completed_run(run_id, expected):
    """Verify completed experiment artifacts and metadata."""

    paths = {
        "metrics": METRICS_DIR / f"{run_id}.json",
        "history": HISTORY_DIR / f"{run_id}.csv",
        "predictions": PREDICTIONS_DIR / f"{run_id}.csv",
        "checkpoint": CHECKPOINT_DIR / f"{run_id}.pt",
    }

    for name, path in paths.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(
                f"Missing or empty {name}: {run_id}"
            )

    with paths["metrics"].open(
        "r", encoding="utf-8"
    ) as file:
        result = json.load(file)

    for key, value in expected.items():
        if result.get(key) != value:
            raise RuntimeError(
                f"Metadata mismatch: {run_id}, {key}"
            )

    if result.get("run_id") != run_id:
        raise RuntimeError("Run identity mismatch.")

    if result.get("pilot") is not False:
        raise RuntimeError("Pilot result in main experiments.")

    if "test_metrics" not in result:
        raise RuntimeError("Missing test metrics.")

    if "validation_metrics" not in result:
        raise RuntimeError("Missing validation metrics.")

    return result


def save_manifest(records, total, elapsed):
    """Persist experiment execution status atomically."""

    summary = {
        "expected_experiments": total,
        "completed_experiments": sum(
            record["status"] in ("COMPLETED", "SKIPPED")
            for record in records
        ),
        "failed_experiments": sum(
            record["status"] == "FAILED"
            for record in records
        ),
        "session_elapsed_seconds": elapsed,
        "updated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "experiments": records,
    }

    path = OUTPUT_DIR / "execution_manifest.json"
    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    temporary.replace(path)


def main():
    with CONFIG_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    for directory in (
        LOG_DIR,
        OUTPUT_DIR,
        METRICS_DIR,
        HISTORY_DIR,
        PREDICTIONS_DIR,
        CHECKPOINT_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    combinations = list(
        itertools.product(
            config["model"]["architectures"],
            config["window"]["sizes"],
            config["model"]["dropout_rates"],
            config["training"]["seeds"],
        )
    )

    total = len(combinations)

    if total != 54:
        raise RuntimeError(
            f"Unexpected experiment count: {total}"
        )

    records = []
    start = time.perf_counter()

    print("=" * 75)
    print("FULL FACTORIAL EXPERIMENT EXECUTION")
    print("=" * 75)
    print("Python:", sys.executable)
    print("Experiments:", total)
    print("Epochs per experiment:", config["training"]["epochs"])
    print("=" * 75)

    for number, combination in enumerate(
        combinations, start=1
    ):
        architecture, window, dropout, seed = combination

        run_id = make_run_id(
            architecture,
            window,
            dropout,
            seed,
        )

        expected = {
            "architecture": architecture,
            "window_size": window,
            "dropout": dropout,
            "seed": seed,
            "epochs": config["training"]["epochs"],
            "batch_size": config["training"]["batch_size"],
            "learning_rate": config["training"]["learning_rate"],
            "hidden_size": config["model"]["hidden_size"],
            "num_layers": config["model"]["num_layers"],
        }

        record = {
            "number": number,
            "run_id": run_id,
            **expected,
        }

        print(
            f"\n[{number:02d}/{total}] {run_id}",
            flush=True,
        )

        run_start = time.perf_counter()

        try:
            metrics_path = METRICS_DIR / f"{run_id}.json"

            if metrics_path.exists():
                result = validate_completed_run(
                    run_id,
                    expected,
                )

                record["status"] = "SKIPPED"

                print("Existing experiment verified.")

            else:
                command = [
                    sys.executable,
                    "-u",
                    str(TRAIN_SCRIPT),
                    "--architecture",
                    architecture,
                    "--window",
                    str(window),
                    "--dropout",
                    str(dropout),
                    "--seed",
                    str(seed),
                ]

                log_path = LOG_DIR / f"{run_id}.log"

                with log_path.open(
                    "w", encoding="utf-8"
                ) as log:
                    process = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        bufsize=1,
                    )

                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end="", flush=True)

                    return_code = process.wait()

                if return_code != 0:
                    raise RuntimeError(
                        f"Experiment exited with code "
                        f"{return_code}"
                    )

                result = validate_completed_run(
                    run_id,
                    expected,
                )

                record["status"] = "COMPLETED"

            record["training_time_seconds"] = (
                result["training_time_seconds"]
            )

            record["best_epoch"] = result["best_epoch"]

            record["validation_macro_f1"] = (
                result["validation_metrics"]["macro_f1"]
            )

        except Exception as error:
            record["status"] = "FAILED"
            record["error"] = str(error)

            records.append(record)

            save_manifest(
                records,
                total,
                time.perf_counter() - start,
            )

            raise

        record["execution_time_seconds"] = (
            time.perf_counter() - run_start
        )

        records.append(record)

        elapsed = time.perf_counter() - start

        save_manifest(records, total, elapsed)

        remaining = total - number

        print("-" * 75)
        print(
            f"PROGRESS: {number}/{total} "
            f"({number / total * 100:.2f}%)"
        )
        print(f"REMAINING EXPERIMENTS: {remaining}")
        print(f"ELAPSED: {elapsed / 60:.2f} minutes")
        print("-" * 75)

    print("\n" + "=" * 75)
    print("FULL EXPERIMENT EXECUTION: PASS")
    print(f"COMPLETED: {len(records)}/{total}")
    print(
        f"TOTAL SESSION TIME: "
        f"{(time.perf_counter() - start) / 60:.2f} minutes"
    )
    print("=" * 75)


if __name__ == "__main__":
    main()
