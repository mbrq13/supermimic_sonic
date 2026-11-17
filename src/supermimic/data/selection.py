"""Disk-backed metadata ordering for diverse, reproducible development subsets."""

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path


def metadata_rows(path, subset, scratch):
  import pyarrow.parquet as pq

  source = pq.ParquetFile(path)
  if subset == "full":
    for batch in source.iter_batches(batch_size=256):
      yield from batch.to_pylist()
    return
  from supermimic.data.prepare import group_split

  with tempfile.TemporaryDirectory(prefix="metadata-", dir=scratch) as tmp:
    connection = sqlite3.connect(Path(tmp) / "index.sqlite")
    try:
      connection.execute(
        "CREATE TABLE clips(category TEXT, split TEXT, rank TEXT, payload TEXT)"
      )
      for batch in source.iter_batches(batch_size=256):
        rows = []
        for row in batch.to_pylist():
          group = f"{row.get('take_date')}:{row.get('take_actor')}"
          rank = hashlib.sha256(str(row["filename"]).encode()).hexdigest()
          rows.append(
            (
              str(row.get("category", "unknown")),
              group_split(group),
              rank,
              json.dumps(row, default=str),
            )
          )
        connection.executemany("INSERT INTO clips VALUES(?,?,?,?)", rows)
      connection.commit()
      query = """SELECT payload FROM
        (SELECT payload, category, split, rank,
         ROW_NUMBER() OVER (PARTITION BY category, split ORDER BY rank) AS ordinal FROM clips)
        ORDER BY ordinal, category, split, rank"""
      for (payload,) in connection.execute(query):
        yield json.loads(payload)
    finally:
      connection.close()
