"""Select 100 images per class from an authorized 40-shard training set."""
from pathlib import Path
import heapq, hashlib, argparse
import pyarrow.parquet as pq


def sample(source, output):
    output.mkdir(parents=True, exist_ok=False)
    pools = [[] for _ in range(1000)]
    for i in range(40):
        part = pq.ParquetFile(source / f"train-{i:05}-of-00040.parquet")
        n = 0
        for batch in part.iter_batches(128, columns=["label", "image"]):
            for row in batch.to_pylist():
                digest = hashlib.sha256(f"42/{i}/{n}".encode()).hexdigest()[:24]
                n += 1
                label = int(row["label"])
                key = int(digest, 16)
                heap = pools[label]
                if len(heap) == 100 and key >= -heap[0][0]:
                    continue
                path = output / f"{label:04}" / (digest + ".jpg")
                path.parent.mkdir(exist_ok=True)
                with path.open("xb") as f:
                    f.write(row["image"]["bytes"])
                heapq.heappush(heap, (-key, path))
                if len(heap) > 100:
                    heapq.heappop(heap)[1].unlink()
        part.close()
    if not all(len(pool) == 100 for pool in pools):
        raise ValueError("Incomplete class coverage")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    sample(args.source, args.output)
