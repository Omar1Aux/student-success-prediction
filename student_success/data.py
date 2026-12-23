"""Read the pinned UCI source or a local semicolon-delimited course export."""

import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from .schema import TARGET

URL = (
    "https://archive.ics.uci.edu/static/public/697/"
    "predict+students+dropout+and+academic+success.zip"
)
SHA256 = "3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae"


def uci_csv(cache: Path) -> bytes:
    """Check both downloaded and cached contents. Never extract arbitrary paths."""
    if cache.exists():
        content = cache.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                content = archive.read("data.csv")
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError(f"UCI checksum mismatch. Inspect {cache} or verify the release.")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(content)
    return content


def clean_csv(content: bytes) -> pd.DataFrame:
    """Normalize CSV syntax and types without estimating anything from the cohort."""
    reader = csv.reader(StringIO(content.decode("utf-8-sig")), delimiter=";", strict=True)
    names = next(reader, [])
    # The university export wrapped the entire header in an extra pair of quotes.
    if len(names) == 1:
        names = next(csv.reader(names, delimiter=";"))
    names = [name.replace("\ufeff", "").replace("\t", "").strip(' "') for name in names]
    if not names or TARGET not in names or len(set(names)) != len(names):
        raise ValueError("Expected distinct semicolon-separated headers including Target")

    rows = []
    for row in reader:
        if len(row) != len(names):
            raise ValueError(f"Unexpected field count on line {reader.line_num}")
        rows.append(row)
    data = pd.DataFrame(rows, columns=names)
    data[TARGET] = data[TARGET].str.strip()
    for name in data.columns.drop(TARGET):
        data[name] = pd.to_numeric(data[name], errors="raise")
    return data
