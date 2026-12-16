# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

import base64
import concurrent.futures
import decimal
import fnmatch
import json
import logging
import os
import subprocess
import sys

import orjson

from osbenchmark import exceptions

# Footer reads are small requests, so their time is mostly network latency.
FOOTER_READ_THREADS = 64

DOWNLOAD_THREADS = 16

_JSON_OPTIONS = orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_APPEND_NEWLINE


def is_glob(path):
    return path is not None and any(c in path for c in "*?[")


def _json_default(value):
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    # orjson serializes datetime but not its subclass pandas.Timestamp,
    # which pyarrow returns for ns timestamps
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _float_matrix(column):
    """
    :param column: A ``pyarrow.Array``.
    :return: A 2D NumPy array if the column holds float lists of one length and no nulls, ``None`` otherwise.
    """
    # pylint: disable=import-outside-toplevel
    import pyarrow as pa
    import pyarrow.compute as pc

    column_type = column.type
    if not (pa.types.is_list(column_type) or pa.types.is_large_list(column_type) or pa.types.is_fixed_size_list(column_type)):
        return None
    if not (pa.types.is_float32(column_type.value_type) or pa.types.is_float64(column_type.value_type)):
        return None
    values = column.flatten()
    if column.null_count or values.null_count:
        return None
    lengths = pc.list_value_length(column).to_numpy()
    if len(lengths) == 0 or (lengths != lengths[0]).any():
        return None
    return values.to_numpy().reshape(len(column), lengths[0])


def _column_values(column, as_float32):
    # pylint: disable=import-outside-toplevel
    import pyarrow as pa

    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    matrix = _float_matrix(column)
    if matrix is None:
        return column.to_pylist(maps_as_pydicts="lossy")
    return matrix.astype("float32", copy=False) if as_float32 else matrix


def to_json_lines(batch, vector_columns=()):
    """
    Converts a record batch into one JSON document per row, in the same form as the lines of a ``bulk`` corpus file.

    :param batch: A ``pyarrow.RecordBatch`` or ``pyarrow.Table``.
    :param vector_columns: Names of list columns to send as float32.
    :return: A list of UTF-8 encoded JSON documents, each terminated by a newline.
    """
    names = batch.schema.names
    values = [_column_values(column, name in vector_columns) for name, column in zip(names, batch.columns)]
    return [orjson.dumps(dict(zip(names, row)), default=_json_default, option=_JSON_OPTIONS) for row in zip(*values)]


def number_of_rows(path):
    """
    :param path: A local path.
    :return: The number of rows in the Parquet file. Only the file footer is read.
    """
    # pylint: disable=import-outside-toplevel
    # pyarrow is imported lazily so that it only loads (and starts its thread pools) in processes that read Parquet.
    import pyarrow.parquet

    return pyarrow.parquet.read_metadata(path).num_rows


def _split_glob(pattern_location):
    """
    :return: The location up to the first path component with a wildcard, and the remaining components.
    """
    parts = pattern_location.split("/")
    first = next(i for i, part in enumerate(parts) if is_glob(part))
    return "/".join(parts[:first]), parts[first:]


def _read_cache(cache_file):
    if not cache_file or not os.path.isfile(cache_file):
        return {}
    with open(cache_file, "rt", encoding="utf-8") as f:
        return {entry["path"]: entry for entry in json.load(f)}


def _write_cache(cache_file, entries):
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    tmp_file = f"{cache_file}.tmp"
    with open(tmp_file, "wt", encoding="utf-8") as f:
        json.dump(entries, f)
    os.replace(tmp_file, cache_file)


def list_files(pattern_location, cache_file=None):
    """
    Lists the files that match a glob and reads the number of rows of each from its footer.

    :param pattern_location: A glob as an absolute local path or a URI, e.g. ``s3://bucket/data/*.parquet``. It
                             matches each path component with ``fnmatch``. ``**`` is not supported.
    :param cache_file: A JSON file that keeps row counts between runs. Only files whose size or modification time
                       changed get their footer read again. Optional.
    :return: A list of ``(location, rows)`` pairs, sorted by location.
    """
    # pylint: disable=import-outside-toplevel
    import pyarrow.fs
    import pyarrow.parquet

    prefix, patterns = _split_glob(pattern_location)
    filesystem, root = pyarrow.fs.FileSystem.from_uri(prefix)
    selector = pyarrow.fs.FileSelector(root, allow_not_found=True, recursive=len(patterns) > 1)
    matches = []
    for info in filesystem.get_file_info(selector):
        parts = info.path[len(root):].lstrip("/").split("/")
        if info.type == pyarrow.fs.FileType.File and len(parts) == len(patterns) and \
                all(fnmatch.fnmatchcase(part, pattern) for part, pattern in zip(parts, patterns)):
            matches.append(info)
    matches.sort(key=lambda info: info.path)

    cached = _read_cache(cache_file)

    def rows(info):
        entry = cached.get(info.path)
        if entry and entry["size"] == info.size and entry["mtime"] == info.mtime_ns:
            return entry["rows"]
        return pyarrow.parquet.read_metadata(info.path, filesystem=filesystem).num_rows

    with concurrent.futures.ThreadPoolExecutor(FOOTER_READ_THREADS) as executor:
        row_counts = list(executor.map(rows, matches))
    files = [(prefix + info.path[len(root):], n) for info, n in zip(matches, row_counts)]
    if cache_file:
        _write_cache(cache_file, [{"path": info.path, "location": location, "size": info.size, "mtime": info.mtime_ns,
                                   "rows": n} for info, (location, n) in zip(matches, files)])
    return files


def cached_files(cache_file):
    """
    :return: The ``(location, rows)`` pairs of the last ``list_files`` call with this cache file, or ``None``.
    """
    entries = _read_cache(cache_file).values()
    if not entries or any("location" not in entry for entry in entries):
        return None
    return [(entry["location"], entry["rows"]) for entry in entries]


def list_files_in_subprocess(pattern_location, cache_file):
    """
    Runs ``list_files`` in a child process, because pyarrow's S3 client must not start in a process that later forks.
    """
    result = subprocess.run([sys.executable, "-m", "osbenchmark.utils.parquet", "list", pattern_location, cache_file],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise exceptions.DataError(f"Cannot list the Parquet files matching [{pattern_location}]: {result.stderr.strip()}")
    return [tuple(f) for f in json.loads(result.stdout)]


def download_files(files, threads=DOWNLOAD_THREADS):
    """
    Downloads files in parallel and prints one line per finished file.

    :param files: A list of ``(url, path)`` pairs. Each file goes to ``path.part`` first and is renamed when complete.
    """
    # pylint: disable=import-outside-toplevel
    import pyarrow.fs

    def download(url, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pyarrow.fs.copy_files(url, f"{path}.part")
        os.replace(f"{path}.part", path)
        return path

    with concurrent.futures.ThreadPoolExecutor(threads) as executor:
        futures = [executor.submit(download, url, path) for url, path in files]
        try:
            for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                print(f"Downloaded [{done}/{len(files)}] [{future.result()}]", flush=True)
        except BaseException:
            executor.shutdown(cancel_futures=True)
            raise


def download_files_in_subprocess(files, on_progress):
    """
    Runs ``download_files`` in a child process, because pyarrow's S3 client must not start in a process that later forks.

    :param on_progress: Called with each progress line.
    """
    with subprocess.Popen([sys.executable, "-m", "osbenchmark.utils.parquet", "download"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        process.stdin.write(json.dumps(files))
        process.stdin.close()
        last_line = ""
        for line in process.stdout:
            last_line = line.strip()
            on_progress(last_line)
    if process.returncode != 0:
        raise exceptions.DataError(f"Cannot download the Parquet files: {last_line}")


def _ranges(sizes, offset, count):
    """
    Yields ``(index, skip, take)`` for each part that overlaps items [offset, offset + count). The parts have the
    given sizes and follow one another.
    """
    first = 0
    remaining = count
    for index, size in enumerate(sizes):
        if remaining <= 0:
            return
        skip = max(offset - first, 0)
        first += size
        if skip >= size:
            continue
        take = min(size - skip, remaining)
        remaining -= take
        yield index, skip, take
    if remaining > 0:
        raise exceptions.DataError(f"Expected [{count}] rows from row [{offset}] but the data ends at row [{first}].")


class ParquetSlice:
    """
    Reads ``number_of_rows`` rows starting at row ``offset`` of the given local files, taken in order as one table, and
    returns them as bulks of JSON documents, like ``params.Slice`` does for bulk files.
    """
    def __init__(self, files, offset, number_of_rows, columns=None, vector_columns=()):
        """
        :param files: A sequence of ``(path, rows)`` pairs.
        :param offset: The first row to read.
        :param number_of_rows: The number of rows to read.
        :param columns: The columns to read. ``None`` reads all columns.
        :param vector_columns: Names of list columns to send as float32.
        """
        self.files = files
        self.offset = offset
        self.number_of_rows = number_of_rows
        self.columns = list(columns) if columns is not None else None
        self.vector_columns = frozenset(vector_columns)
        self.file_name = None
        self.bulks = None
        self.logger = logging.getLogger(__name__)

    def open(self, file_name, _mode, bulk_size):
        self.file_name = file_name
        self.logger.info("Will read [%d] rows from [%s] starting from row [%d] with bulk size [%d].",
                         self.number_of_rows, file_name, self.offset, bulk_size)
        self.bulks = self._bulks(bulk_size)
        return self

    def close(self):
        self.bulks.close()

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.bulks)
        except (StopIteration, exceptions.DataError):
            raise
        except Exception as e:
            raise exceptions.DataError(f"Could not read [{self}]: {e}") from e

    def _tables(self):
        """
        Yields tables that together hold the rows of this slice, at most one row group each.
        """
        # pylint: disable=import-outside-toplevel
        import pyarrow.parquet

        for index, skip, take in _ranges([rows for _, rows in self.files], self.offset, self.number_of_rows):
            path = self.files[index][0]
            try:
                with pyarrow.parquet.ParquetFile(path) as parquet_file:
                    metadata = parquet_file.metadata
                    row_group_sizes = [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]
                    for row_group, row_group_skip, row_group_take in _ranges(row_group_sizes, skip, take):
                        table = parquet_file.read_row_group(row_group, columns=self.columns, use_threads=False)
                        yield table.slice(row_group_skip, row_group_take)
            except (OSError, ValueError, exceptions.DataError) as e:
                raise exceptions.DataError(f"Could not read [{path}]: {e}") from e

    def _bulks(self, bulk_size):
        """
        Yields bulks of ``bulk_size`` documents. Only the last bulk may be smaller, even when a bulk spans files.
        """
        pending = []
        for table in self._tables():
            start = 0
            while start < table.num_rows:
                size = min(bulk_size - len(pending), table.num_rows - start)
                pending.extend(to_json_lines(table.slice(start, size), self.vector_columns))
                start += size
                if len(pending) == bulk_size:
                    yield pending
                    pending = []
        if pending:
            yield pending

    def __str__(self):
        return "%s[%d;%d]" % (self.file_name, self.offset, self.offset + self.number_of_rows)


def main(args):
    # pylint: disable=broad-except
    try:
        if len(args) == 3 and args[0] == "list":
            print(json.dumps(list_files(args[1], args[2])))
        elif args == ["download"]:
            download_files(json.load(sys.stdin))
        else:
            sys.exit("Usage: python -m osbenchmark.utils.parquet list PATTERN_LOCATION CACHE_FILE | download < FILES_JSON")
    except Exception as e:
        sys.exit(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
