"""ingest jobs end to end."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from postiz_uploader import errors
from postiz_uploader.config import get_settings
from postiz_uploader.pipeline import process
from postiz_uploader.probe import probe
from postiz_uploader.schema import validate_result
from tests.conftest import needs_ffmpeg


@pytest.fixture(autouse=True)
def _work(work_dir):
    yield


def _job(bucket, name, *, via="direct", video=True, audio=True, **extra) -> dict:
    job = {
        "version": 1,
        "type": "ingest",
        "reference": "source_1",
        "source": {"url": f"{bucket['base']}/{name}", "via": via},
        **extra,
    }
    if video:
        job["video"] = {"url": f"{bucket['base']}/ingest/{via}-source.mp4?X-Amz-Signature=fake"}
    if audio:
        job["audio"] = {"url": f"{bucket['base']}/ingest/{via}-audio.ogg"}
    return job


def _streams(path: str) -> list[str]:
    cmd = [get_settings().ffprobe_bin, "-v", "error", "-show_entries", "stream=codec_name,sample_rate,channels",
           "-of", "csv=p=0", path]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()


def _stage(bucket, fixtures_dir, name):
    shutil.copy(os.path.join(fixtures_dir, name), os.path.join(bucket["root"], name))


@needs_ffmpeg
def test_direct_source_gets_a_faststart_mp4_and_speech_audio(bucket, fixtures_dir):
    _stage(bucket, fixtures_dir, "compliant-no-faststart.mp4")
    result = process(_job(bucket, "compliant-no-faststart.mp4"))
    validate_result(result)
    assert result["status"] == "completed", result
    assert result["source"]["via"] == "direct" and result["source"]["width"] == 1920
    assert result["video"]["video_codec"] == "h264"

    video = probe(get_settings().ffprobe_bin, os.path.join(bucket["root"], "ingest/direct-source.mp4"))
    assert video.faststart is True and (video.width, video.height) == (1920, 1080)
    streams = _streams(os.path.join(bucket["root"], "ingest/direct-audio.ogg"))
    assert streams == ["opus,16000,1"] or streams == ["opus,48000,1"]  # ffprobe reports Opus at its 48k clock
    assert result["audio"]["sample_rate"] == 16000 and result["audio"]["bytes"] < 40_000


@needs_ffmpeg
def test_audio_only_ingest_uploads_no_video(bucket, fixtures_dir):
    _stage(bucket, fixtures_dir, "talk-8s.mp4")
    result = process(_job(bucket, "talk-8s.mp4", video=False))
    assert result["status"] == "completed", result
    assert result["video"] is None and result["audio"]["codec"] == "opus"


@needs_ffmpeg
def test_probe_accepts_an_audio_file_only_for_an_audio_only_ingest(tmp_path):
    from postiz_uploader.errors import JobError

    path = str(tmp_path / "speech.aac")
    subprocess.run(
        [get_settings().ffmpeg_bin, "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
         "-c:a", "aac", "-f", "adts", path],
        check=True,
    )
    info = probe(get_settings().ffprobe_bin, path, audio_only=True)
    assert info.has_audio and info.video_codec is None and (info.width, info.height) == (0, 0)

    with pytest.raises(JobError) as refused:
        probe(get_settings().ffprobe_bin, path)
    assert refused.value.code == errors.UNSUPPORTED_INPUT


@needs_ffmpeg
def test_too_long_fails_but_still_reports_the_duration(bucket, fixtures_dir):
    _stage(bucket, fixtures_dir, "talk-8s.mp4")
    result = process(_job(bucket, "talk-8s.mp4", limits={"max_duration_seconds": 5}))
    validate_result(result)
    assert result["failure"]["code"] == errors.DURATION_TOO_LONG
    assert result["source"]["duration_seconds"] == pytest.approx(8, abs=0.2)


@needs_ffmpeg
def test_a_source_without_audio_cannot_feed_a_transcript(bucket, fixtures_dir):
    _stage(bucket, fixtures_dir, "no-audio.mp4")
    result = process(_job(bucket, "no-audio.mp4"))
    assert result["failure"]["code"] == errors.UNSUPPORTED_INPUT


def test_only_direct_sources_are_accepted(bucket):
    for via in ("page", "", None):
        result = process(_job(bucket, "x.mp4", via=via))
        validate_result(result)
        assert result["failure"]["code"] == errors.INVALID_JOB and result["failure"]["retryable"] is False


def test_a_source_host_outside_the_allowlist_is_refused(bucket):
    job = _job(bucket, "x.mp4")
    job["source"]["url"] = "https://example.com/x.mp4"
    result = process(job)
    validate_result(result)
    assert result["failure"]["code"] == errors.SOURCE_HOST_NOT_ALLOWED


def test_an_ingest_job_needs_at_least_one_output(bucket):
    result = process(_job(bucket, "x.mp4", video=False, audio=False))
    validate_result(result)
    assert result["type"] == "ingest" and result["failure"]["code"] == errors.INVALID_JOB
