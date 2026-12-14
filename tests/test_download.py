"""download.download_file: never leave a partial file where THREDDS reads it."""

import requests
import responses

from ioos_model_comparisons.download import download_file, temp_path

URL = "https://example.test/rtofs.20261208/rtofs_glo_3dz_f024_6hrly_hvr_US_east.nc"
BODY = b"x" * 5000


def _quiet(*_a, **_k):
    pass


def _dest(tmp_path):
    return tmp_path / "rtofs_glo_3dz_f024_6hrly_hvr_US_east.nc"


@responses.activate
def test_fresh_download(tmp_path):
    responses.get(URL, body=BODY)
    dest = _dest(tmp_path)
    assert download_file(URL, dest, backoff=0, log=_quiet)
    assert dest.read_bytes() == BODY
    assert not temp_path(dest).exists()


@responses.activate
def test_connection_dropped_midway_leaves_nothing_then_retries(tmp_path):
    # The December 2026 failure: the stream dies partway. Not an HTTPError,
    # so the old code crashed and left the partial file in place.
    responses.get(URL, body=requests.exceptions.ChunkedEncodingError("connection reset"))
    responses.get(URL, body=BODY)
    dest = _dest(tmp_path)
    assert download_file(URL, dest, backoff=0, log=_quiet)
    assert dest.read_bytes() == BODY
    assert list(tmp_path.iterdir()) == [dest]


@responses.activate
def test_every_attempt_fails_leaves_no_file(tmp_path):
    for _ in range(3):
        responses.get(URL, body=requests.exceptions.ConnectionError("down"))
    dest = _dest(tmp_path)
    assert not download_file(URL, dest, retries=3, backoff=0, log=_quiet)
    assert list(tmp_path.iterdir()) == []


@responses.activate
def test_short_body_is_not_renamed_into_place(tmp_path):
    # Server declares 5000 bytes but sends 3000: whichever way requests
    # reports it (exception or short file), nothing lands at dest.
    for _ in range(2):
        responses.get(URL, body=BODY[:3000], headers={"Content-Length": "5000"},
                      auto_calculate_content_length=False)
    dest = _dest(tmp_path)
    assert not download_file(URL, dest, retries=2, backoff=0, log=_quiet)
    assert list(tmp_path.iterdir()) == []


@responses.activate
def test_404_is_not_retried(tmp_path):
    responses.get(URL, status=404)
    dest = _dest(tmp_path)
    assert not download_file(URL, dest, retries=3, backoff=0, log=_quiet)
    assert len(responses.calls) == 1
    assert not dest.exists()


@responses.activate
def test_existing_complete_file_is_skipped(tmp_path):
    dest = _dest(tmp_path)
    dest.write_bytes(BODY)
    responses.head(URL, headers={"Content-Length": str(len(BODY))})
    assert download_file(URL, dest, backoff=0, log=_quiet)
    assert [c.request.method for c in responses.calls] == ["HEAD"]


@responses.activate
def test_existing_truncated_file_is_replaced(tmp_path):
    dest = _dest(tmp_path)
    dest.write_bytes(BODY[:1234])
    responses.head(URL, headers={"Content-Length": str(len(BODY))})
    responses.get(URL, body=BODY)
    assert download_file(URL, dest, backoff=0, log=_quiet)
    assert dest.read_bytes() == BODY


@responses.activate
def test_existing_truncated_file_removed_if_redownload_fails(tmp_path):
    # A file the source proves incomplete must not stay where THREDDS reads it.
    dest = _dest(tmp_path)
    dest.write_bytes(BODY[:1234])
    responses.head(URL, headers={"Content-Length": str(len(BODY))})
    responses.get(URL, body=requests.exceptions.ConnectionError("down"))
    assert not download_file(URL, dest, retries=1, backoff=0, log=_quiet)
    assert not dest.exists()


@responses.activate
def test_existing_file_kept_when_source_cannot_be_asked(tmp_path):
    # e.g. AWS 404 for a file that came from NOMADS: never delete what we
    # can't check.
    dest = _dest(tmp_path)
    dest.write_bytes(BODY)
    responses.head(URL, status=404, body="<Error>NoSuchKey</Error>")
    assert download_file(URL, dest, backoff=0, log=_quiet)
    assert dest.read_bytes() == BODY


def test_temp_name_is_invisible_to_thredds_scans(tmp_path):
    tmp = temp_path(_dest(tmp_path))
    assert tmp.parent == tmp_path
    assert tmp.name.startswith(".")
    assert ".nc" not in tmp.name and "hvr" not in tmp.name
