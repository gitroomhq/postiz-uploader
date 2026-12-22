"""Ingest stage: fetch a long source once -> faststart MP4 and speech-grade audio."""

from __future__ import annotations

import os
import time

from postiz_uploader import errors, ffmpeg
from postiz_uploader.config import Settings
from postiz_uploader.download import download, host_allowed
from postiz_uploader.errors import JobError
from postiz_uploader.log import get_logger, log, redact_url
from postiz_uploader.probe import SourceInfo, probe
from postiz_uploader.schema import IngestJob, VideoRules
from postiz_uploader.sniff import sniff
from postiz_uploader.upload import upload

logger = get_logger(__name__)
SNIFF_BYTES = 512


def _remaining(deadline: float) -> float:
    return deadline - time.monotonic()


def _check_duration(duration: float | None, job: IngestJob) -> None:
    if duration is not None and duration > job.limits.max_duration_seconds:
        raise JobError(
            errors.DURATION_TOO_LONG, f"duration {duration:.1f}s exceeds {job.limits.max_duration_seconds}s"
        )


def _fetch(job: IngestJob, workdir: str, settings: Settings, deadline: float, max_bytes: int, partial: dict):
    if not host_allowed(job.source.url, settings.allowed_source_hosts):
        raise JobError(
            errors.SOURCE_HOST_NOT_ALLOWED, f"host of source.url is not allowed: {redact_url(job.source.url)}"
        )
    path = os.path.join(workdir, "input")
    download(job.source.url, path, max_bytes=max_bytes, deadline=deadline)
    with open(path, "rb") as fh:
        sniffed = sniff(fh.read(SNIFF_BYTES))
    if sniffed is None or sniffed.kind != "video":
        raise JobError(errors.UNSUPPORTED_INPUT, "source is not a video file")
    partial["source"] = {"via": "direct"}
    return path


def _video_block(info: SourceInfo, content_type: str) -> dict:
    return {
        "width": info.width,
        "height": info.height,
        "duration_seconds": info.duration_seconds,
        "bytes": info.bytes,
        "content_type": content_type,
        "video_codec": info.video_codec,
        "audio_codec": info.audio_codec,
        "fps": info.fps,
    }


def process_ingest(
    job: IngestJob, workdir: str, settings: Settings, deadline: float, timing: dict, partial: dict
) -> dict:
    max_bytes = min(job.limits.max_input_bytes, settings.max_input_bytes_cap)

    video_path = None
    video = None
    audio_path = None
    audio = None

    t = time.monotonic()
    media_path = _fetch(job, workdir, settings, deadline, max_bytes, partial)
    timing["download"] = int((time.monotonic() - t) * 1000)

    t = time.monotonic()
    info = probe(
        settings.ffprobe_bin, media_path, timeout=min(60, max(_remaining(deadline), 1)), audio_only=not job.video
    )
    timing["probe"] = int((time.monotonic() - t) * 1000)
    partial["source"].update(
        {
            "duration_seconds": info.duration_seconds,
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "video_codec": info.video_codec,
            "audio_codec": info.audio_codec,
            "bytes": info.bytes,
        }
    )
    log(logger, "fetched", reference=job.reference, bytes=info.bytes)
    _check_duration(info.duration_seconds, job)
    if job.audio and not info.has_audio:
        raise JobError(errors.UNSUPPORTED_INPUT, "source has no audio track to extract")

    t = time.monotonic()
    if job.video:
        rules = VideoRules()
        if info.container == "mp4" and info.faststart is True:
            video_path, out_info = media_path, info
        else:
            video_path = os.path.join(workdir, "source.mp4")
            outcome = ffmpeg.run(
                ffmpeg.build_remux(settings.ffmpeg_bin, media_path, video_path, info, rules),
                timeout=_remaining(deadline),
            )
            if outcome.returncode != 0:
                raise JobError(
                    errors.ENCODE_FAILED,
                    f"remux to mp4 failed with status {outcome.returncode}",
                    stderr_tail=outcome.stderr_tail,
                )
            out_info = probe(settings.ffprobe_bin, video_path, timeout=min(60, max(_remaining(deadline), 1)))
        video = _video_block(out_info, job.video.content_type)

    if job.audio:
        audio_path = os.path.join(workdir, "audio.ogg")
        outcome = ffmpeg.run(
            ffmpeg.build_audio_extract(
                settings.ffmpeg_bin,
                media_path,
                audio_path,
                bitrate_kbps=job.audio.bitrate_kbps,
                sample_rate=job.audio.sample_rate,
            ),
            timeout=_remaining(deadline),
        )
        if outcome.returncode != 0 or not os.path.exists(audio_path):
            raise JobError(
                errors.ENCODE_FAILED,
                f"audio extract failed with status {outcome.returncode}",
                stderr_tail=outcome.stderr_tail,
            )
        audio = {
            "duration_seconds": info.duration_seconds,
            "bytes": os.path.getsize(audio_path),
            "content_type": job.audio.content_type,
            "codec": "opus",
            "bitrate_kbps": job.audio.bitrate_kbps,
            "sample_rate": job.audio.sample_rate,
        }
    timing["process"] = int((time.monotonic() - t) * 1000)

    if _remaining(deadline) <= 0:
        raise JobError(errors.TIMEOUT, "job timeout reached before upload", retryable=True)
    t = time.monotonic()
    if video_path and job.video:
        upload(video_path, job.video.url, job.video.content_type)
    if audio_path and job.audio:
        upload(audio_path, job.audio.url, job.audio.content_type)
    timing["upload"] = int((time.monotonic() - t) * 1000)

    return {
        "status": "completed",
        "source": partial["source"],
        "video": video,
        "audio": audio,
    }
