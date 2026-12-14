"""Download one file over HTTP without ever leaving a partial file in place.

Used by the RTOFS harvesters (scripts/harvest/grab_rtofs_aws.py,
grab_rtofs_archv_aws.py). The files they write are read straight off disk by
the THREDDS aggregation behind rtofs_us_east_scraped, where a single
truncated file makes the whole dataset fail to open (December 2026: a NOMADS
download died partway through, the harvester only checked "exists and is not
empty", and the Atlantic map crons produced nothing for a week).

So:
- The body is streamed to a hidden temporary file in the same directory and
  renamed over the destination only once its size matches Content-Length.
  The temporary name contains neither ".nc" nor the original file name, so
  no THREDDS scan pattern can pick it up, and a killed process leaves only
  that temporary file behind, which the next run overwrites.
- Network errors of every kind (connection reset, read timeout, chunked
  encoding) are retried, not just HTTP status errors.
- An existing destination is re-downloaded only when the source reports a
  different size. If the source cannot be asked (404, offline), the existing
  file is kept: an unverifiable file is never deleted.
"""

import hashlib
import os
import time
from pathlib import Path

import requests
from tqdm import tqdm

CHUNK = 1024 * 1024


def remote_size(url, timeout=10):
    """Content-Length of *url* from a HEAD request, or None if the source
    can't say (any non-200 answer, no header, or a network error)."""
    try:
        r = requests.head(url, timeout=timeout, allow_redirects=True)
    except requests.exceptions.RequestException:
        return None
    if r.status_code != 200:
        return None
    try:
        size = int(r.headers.get("content-length", ""))
    except ValueError:
        return None
    return size if size > 0 else None


def temp_path(destination):
    """The hidden temporary file a download of *destination* streams into."""
    destination = Path(destination)
    tag = hashlib.md5(destination.name.encode()).hexdigest()[:12]
    return destination.parent / f".download-{tag}.tmp"


def download_file(url, destination, retries=3, timeout=(10, 300), backoff=5.0, log=print):
    """Download *url* to *destination*.

    Returns True if *destination* now holds the file: freshly downloaded with
    the size the server declared, or already present and either matching the
    source's size or not checkable against it. Returns False if nothing
    usable could be fetched from this URL, so the caller can try another
    source; in that case *destination* is left as it was, except that a file
    the source proved incomplete (wrong size) is removed.
    """
    destination = Path(destination)
    known_bad = False

    if destination.exists() and destination.stat().st_size > 0:
        have = destination.stat().st_size
        expected = remote_size(url)
        if expected is None:
            log(f"{destination.name} already exists; this source can't confirm its size. Keeping it.")
            return True
        if have == expected:
            log(f"{destination.name} already exists and matches the source size. Skipping download.")
            return True
        log(f"{destination.name} is {have} bytes but the source has {expected}; re-downloading.")
        known_bad = True

    tmp = temp_path(destination)
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0) or 0)
                with open(tmp, "wb") as f, tqdm(total=total or None, unit="B", unit_scale=True,
                                                desc=destination.name, disable=None) as bar:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        bar.update(len(chunk))
            got = tmp.stat().st_size
            if got > 0 and (not total or got == total):
                os.replace(tmp, destination)
                log(f"Successfully downloaded {destination.name}")
                return True
            log(f"Incomplete download of {destination.name} ({got} of {total} bytes), "
                f"attempt {attempt}/{retries}")
        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status is not None and 400 <= status < 500:
                log(f"{url} returned an error: {e}")
                break  # not there; retrying won't help
            log(f"{url} returned an error: {e}, attempt {attempt}/{retries}")
        except requests.exceptions.RequestException as e:
            log(f"Network error downloading {destination.name}: {e!r}, attempt {attempt}/{retries}")
        if attempt < retries and backoff:
            time.sleep(backoff * attempt)

    if tmp.exists():
        tmp.unlink()
    if known_bad and destination.exists():
        destination.unlink()
        log(f"Removed incomplete {destination.name}")
    return False
