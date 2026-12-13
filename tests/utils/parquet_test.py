# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

import datetime
import decimal
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from osbenchmark import exceptions
from osbenchmark.utils import parquet


def write_ids(path, rows, row_group_size, first_id=0):
    pq.write_table(pa.table({"id": pa.array(range(first_id, first_id + rows), pa.int64())}), path, row_group_size=row_group_size)
    return str(path), rows


def read_all(source, bulk_size):
    source.open("docs", "rt", bulk_size)
    try:
        return list(source)
    finally:
        source.close()


def ids(bulk):
    return [json.loads(line)["id"] for line in bulk]


def test_returns_full_bulks_across_row_groups(tmp_path):
    files = [write_ids(tmp_path / "docs.parquet", rows=50, row_group_size=7)]

    bulks = read_all(parquet.ParquetSlice(files, 0, 50), bulk_size=10)

    assert [ids(bulk) for bulk in bulks] == [list(range(start, start + 10)) for start in range(0, 50, 10)]


def test_reads_only_the_requested_row_range(tmp_path):
    files = [write_ids(tmp_path / "docs.parquet", rows=50, row_group_size=7)]

    bulks = read_all(parquet.ParquetSlice(files, 13, 20), bulk_size=8)

    assert [len(bulk) for bulk in bulks] == [8, 8, 4]
    assert [doc_id for bulk in bulks for doc_id in ids(bulk)] == list(range(13, 33))


def test_returns_full_bulks_across_files(tmp_path):
    files = [write_ids(tmp_path / f"part-{i}.parquet", rows=10, row_group_size=4, first_id=i * 10) for i in range(3)]

    bulks = read_all(parquet.ParquetSlice(files, 5, 22), bulk_size=6)

    assert [len(bulk) for bulk in bulks] == [6, 6, 6, 4]
    assert [doc_id for bulk in bulks for doc_id in ids(bulk)] == list(range(5, 27))


def test_does_not_open_files_outside_the_range(tmp_path):
    files = [(str(tmp_path / "missing-1.parquet"), 10),
             write_ids(tmp_path / "part.parquet", rows=10, row_group_size=4, first_id=10),
             (str(tmp_path / "missing-2.parquet"), 10)]

    bulks = read_all(parquet.ParquetSlice(files, 12, 8), bulk_size=5)

    assert [ids(bulk) for bulk in bulks] == [[12, 13, 14, 15, 16], [17, 18, 19]]


def test_raises_data_error_if_files_hold_fewer_rows(tmp_path):
    files = [write_ids(tmp_path / "docs.parquet", rows=10, row_group_size=4)]
    source = parquet.ParquetSlice(files, 6, 100).open("docs", "rt", 3)

    assert ids(next(source)) == [6, 7, 8]
    with pytest.raises(exceptions.DataError, match="ends at row"):
        next(source)
    source.close()


def test_keeps_raising_stop_iteration_once_exhausted(tmp_path):
    files = [write_ids(tmp_path / "docs.parquet", rows=3, row_group_size=3)]
    source = parquet.ParquetSlice(files, 0, 3).open("docs", "rt", 10)

    assert len(next(source)) == 3
    for _ in range(2):
        with pytest.raises(StopIteration):
            next(source)
    source.close()


def test_raises_data_error_if_file_cannot_be_read(tmp_path):
    source = parquet.ParquetSlice([(str(tmp_path / "missing.parquet"), 10)], 0, 10).open("docs", "rt", 10)

    with pytest.raises(exceptions.DataError, match="missing.parquet"):
        next(source)
    with pytest.raises(StopIteration):
        next(source)
    source.close()


def test_stops_reading_once_closed(tmp_path):
    files = [write_ids(tmp_path / "docs.parquet", rows=1000, row_group_size=100)]
    source = parquet.ParquetSlice(files, 0, 1000).open("docs", "rt", 1)

    next(source)
    source.close()

    with pytest.raises(StopIteration):
        next(source)


def test_reads_only_the_selected_columns(tmp_path):
    path = str(tmp_path / "docs.parquet")
    pq.write_table(pa.table({"id": [1, 2], "name": ["a", "b"], "embedding": [[0.5, 1.0], [1.5, 2.0]]}), path)

    bulks = read_all(parquet.ParquetSlice([(path, 2)], 0, 2, columns=["embedding", "id"]), bulk_size=10)

    assert bulks == [[b'{"embedding":[0.5,1.0],"id":1}\n', b'{"embedding":[1.5,2.0],"id":2}\n']]


def test_sends_vector_columns_as_float32():
    batch = pa.RecordBatch.from_pydict({
        "embedding": pa.array([[0.1, 0.2], [0.3, 0.4]], pa.list_(pa.float64())),
        "scores": pa.array([[0.1 + 0.2], [0.5]], pa.list_(pa.float64())),
        "fixed": pa.array([[1.25, 2.5], [3.0, 4.0]], pa.list_(pa.float32(), 2)),
    })

    assert parquet.to_json_lines(batch.slice(1, 1), vector_columns={"embedding", "fixed"}) == [
        b'{"embedding":[0.3,0.4],"scores":[0.5],"fixed":[3.0,4.0]}\n'
    ]
    assert parquet.to_json_lines(batch.slice(0, 1), vector_columns={"embedding"})[0] == \
        b'{"embedding":[0.1,0.2],"scores":[0.30000000000000004],"fixed":[1.25,2.5]}\n'


def test_converts_ragged_and_null_lists_like_other_columns():
    batch = pa.RecordBatch.from_pydict({
        "ragged": pa.array([[0.5], [1.0, 2.0]], pa.list_(pa.float32())),
        "with_null": pa.array([[0.5, None], [1.0, 2.0]], pa.list_(pa.float32())),
        "null_list": pa.array([None, [1.0]], pa.list_(pa.float32())),
    })

    assert parquet.to_json_lines(batch, vector_columns={"ragged", "with_null", "null_list"}) == [
        b'{"ragged":[0.5],"with_null":[0.5,null],"null_list":null}\n',
        b'{"ragged":[1.0,2.0],"with_null":[1.0,2.0],"null_list":[1.0]}\n',
    ]


def test_converts_rows_to_json_documents():
    batch = pa.RecordBatch.from_pydict({
        "@timestamp": pa.array([datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)], pa.timestamp("ms", tz="UTC")),
        "day": pa.array([datetime.date(2026, 1, 2)]),
        "price": pa.array([decimal.Decimal("12.50")], pa.decimal128(5, 2)),
        "raw": pa.array([b"\x00\x01"]),
        "text": ["ünïcode \"quoted\""],
        "missing": pa.array([None], pa.int64()),
        "tags": [["a", "b"]],
        "geo": [{"city": "Berlin"}],
        "attributes": pa.array([[("k", 1)]], pa.map_(pa.string(), pa.int64())),
    })

    assert parquet.to_json_lines(batch) == [
        '{"@timestamp":"2026-01-02T03:04:05+00:00","day":"2026-01-02","price":12.5,"raw":"AAE=","text":"ünïcode \\"quoted\\"",'
        '"missing":null,"tags":["a","b"],"geo":{"city":"Berlin"},"attributes":{"k":1}}\n'.encode("utf-8")
    ]


def test_number_of_rows_reads_the_footer(tmp_path):
    location, _ = write_ids(tmp_path / "docs.parquet", rows=42, row_group_size=10)

    assert parquet.number_of_rows(location) == 42


@pytest.fixture
def dataset(tmp_path):
    for day, rows in [("2026-11-02", [3, 5]), ("2026-11-03", [7])]:
        os.makedirs(tmp_path / "data" / day)
        for i, n in enumerate(rows):
            write_ids(tmp_path / "data" / day / f"part-{i}.parquet", rows=n, row_group_size=2)
    write_ids(tmp_path / "data" / "2026-11-02" / "notes.parquet.tmp", rows=1, row_group_size=1)
    os.makedirs(tmp_path / "data" / "other")
    write_ids(tmp_path / "data" / "other" / "part-0.parquet", rows=1, row_group_size=1)
    return str(tmp_path / "data")


def test_lists_matching_files_in_order(dataset):
    assert parquet.list_files(f"{dataset}/2026-11-*/*.parquet") == [
        (f"{dataset}/2026-11-02/part-0.parquet", 3),
        (f"{dataset}/2026-11-02/part-1.parquet", 5),
        (f"{dataset}/2026-11-03/part-0.parquet", 7),
    ]
    assert parquet.list_files(f"{dataset}/2026-11-02/part-[1]*") == [(f"{dataset}/2026-11-02/part-1.parquet", 5)]
    assert parquet.list_files(f"{dataset}/missing/*.parquet") == []


def test_reuses_cached_row_counts_for_unchanged_files(dataset, tmp_path, monkeypatch):
    cache_file = str(tmp_path / "cache" / "listing.json")
    pattern = f"{dataset}/2026-11-02/*.parquet"
    assert parquet.list_files(pattern, cache_file) == [(f"{dataset}/2026-11-02/part-0.parquet", 3),
                                                      (f"{dataset}/2026-11-02/part-1.parquet", 5)]
    write_ids(f"{dataset}/2026-11-02/part-1.parquet", rows=6, row_group_size=2)
    read_footers = []
    read_metadata = pq.read_metadata

    def recording_read_metadata(where, **kwargs):
        read_footers.append(where)
        return read_metadata(where, **kwargs)

    monkeypatch.setattr(pq, "read_metadata", recording_read_metadata)

    assert parquet.list_files(pattern, cache_file) == [(f"{dataset}/2026-11-02/part-0.parquet", 3),
                                                      (f"{dataset}/2026-11-02/part-1.parquet", 6)]
    assert read_footers == [f"{dataset}/2026-11-02/part-1.parquet"]


def test_returns_the_cached_listing(dataset, tmp_path):
    cache_file = str(tmp_path / "listing.json")
    assert parquet.cached_files(cache_file) is None

    files = parquet.list_files(f"{dataset}/2026-11-02/*.parquet", cache_file)

    assert parquet.cached_files(cache_file) == files


def test_lists_files_in_a_subprocess(dataset, tmp_path):
    assert parquet.list_files_in_subprocess(f"{dataset}/2026-11-03/*.parquet", str(tmp_path / "listing.json")) == [
        (f"{dataset}/2026-11-03/part-0.parquet", 7)
    ]


def test_raises_data_error_if_listing_fails(dataset, tmp_path):
    os.makedirs(f"{dataset}/broken")
    with open(f"{dataset}/broken/part-0.parquet", "wb") as f:
        f.write(b"not parquet")

    with pytest.raises(exceptions.DataError, match="broken/\\*.parquet"):
        parquet.list_files_in_subprocess(f"{dataset}/broken/*.parquet", str(tmp_path / "listing.json"))


def test_downloads_files_in_a_subprocess(dataset, tmp_path):
    target = tmp_path / "local"
    progress = []

    parquet.download_files_in_subprocess([(f"{dataset}/2026-11-02/part-{i}.parquet", str(target / "day" / f"part-{i}.parquet"))
                                          for i in range(2)], progress.append)

    assert parquet.number_of_rows(str(target / "day" / "part-0.parquet")) == 3
    assert parquet.number_of_rows(str(target / "day" / "part-1.parquet")) == 5
    assert sorted(os.listdir(target / "day")) == ["part-0.parquet", "part-1.parquet"]
    assert [line.split("]")[0] for line in progress] == ["Downloaded [1/2", "Downloaded [2/2"]


def test_raises_data_error_if_download_fails(tmp_path):
    with pytest.raises(exceptions.DataError, match="missing.parquet"):
        parquet.download_files_in_subprocess([(str(tmp_path / "missing.parquet"), str(tmp_path / "local" / "x.parquet"))],
                                             lambda line: None)
