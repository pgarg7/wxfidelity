"""No file of the package may contain machine- or organisation-specific details.

Checks generic patterns only (absolute home folders, private storage URLs, cloud login profiles, account identifiers,
private network addresses, internal host names, e-mail addresses and credential formats), so that this test itself
names nothing it guards against.
"""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_BUCKETS = ("noaa-gfs-bdp-pds", "ecmwf-forecasts", "gcp-public-data-arco-era5", "weatherbench2", "example-bucket",
                  "my-bucket", "<")
PATTERNS = {
    "absolute home folder": re.compile(r"/(home|Users)/[A-Za-z0-9_.-]+"),
    "storage URL": re.compile(r"\b(s3|gs)://([A-Za-z0-9<][A-Za-z0-9._<>-]*)"),
    "cloud login profile": re.compile(r"profile_name\s*=\s*['\"]\w|--profile\s+[A-Za-z]"),
    "cloud account identifier": re.compile(r"arn:aw[s]:|\b\d{12}_[A-Za-z]|amazonaws\.com/\d{12}"),
    "private network address": re.compile(r"\b(10\.\d{1,3}|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
    "internal host name": re.compile(r"[A-Za-z0-9-]+\.(int|corp|internal|lan)\b(?![.(])|\bdevops\."),
    "e-mail address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}\b"),
    "credential": re.compile(r"AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY|\bsk-[A-Za-z0-9_-]{20,}|\bgh[pousr]_[A-Za-z0-9]{30,}"),
}
ALLOWED_EMAILS = ("noreply@anthropic.com",)


def tracked_files():
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    for name in out.stdout.splitlines():
        p = ROOT / name
        if p.is_file() and p.stat().st_size < 5_000_000:
            try:
                yield name, p.read_text()
            except UnicodeDecodeError:
                continue


def test_no_internal_details():
    problems = []
    for name, text in tracked_files():
        for what, pat in PATTERNS.items():
            for m in pat.finditer(text):
                s = m.group(0)
                if what == "storage URL" and m.group(2).startswith(PUBLIC_BUCKETS):
                    continue
                if what == "e-mail address" and s in ALLOWED_EMAILS:
                    continue
                line = text.count("\n", 0, m.start()) + 1
                problems.append(f"{name}:{line}: {what}: {s!r}")
    assert not problems, "machine- or organisation-specific details found:\n" + "\n".join(problems)
