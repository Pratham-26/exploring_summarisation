"""Download nebius/SWE-rebench-openhands-trajectories, filter to resolved traces,
and store locally as zstd-compressed parquet.

Public dataset (CC-BY-4.0) - no token required.

Result:
  data/traces/resolved.parquet  - ~32k successful OpenHands traces

Note: `trajectory[].tool_calls[].function.arguments` is stringified JSON in the
source; deserialize with json.loads at load time (handled by the Milestone 2
loader, not here - we preserve the native storage format).
"""

from pathlib import Path

import datasets
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ID = "nebius/SWE-rebench-openhands-trajectories"
STORE_PATH = Path(__file__).resolve().parent.parent / "data" / "traces" / "resolved.parquet"


def main() -> None:
    print(f"Loading {REPO_ID!r} (full set, ~2 GB) ...")
    ds = datasets.load_dataset(REPO_ID, split="train")
    table = ds.data
    print(f"  total rows: {table.num_rows:,}")

    print("Filtering to resolved == 1 (Arrow-level) ...")
    mask = pc.equal(table["resolved"], 1)
    resolved_table = table.filter(mask)
    print(f"  resolved rows: {resolved_table.num_rows:,}")

    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {STORE_PATH} (zstd, streamed) ...")
    writer = pq.ParquetWriter(str(STORE_PATH), resolved_table.schema, compression="zstd")
    try:
        n = 0
        for batch in resolved_table.to_batches(max_chunksize=50_000):
            writer.write_batch(batch)
            n += batch.num_rows
            print(f"  wrote {n:,} rows")
    finally:
        writer.close()
    size_gb = STORE_PATH.stat().st_size / 1e9
    print(f"Stored resolved traces to: {STORE_PATH} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
