"""Saved reference-prompt KV prefixes (reference_kv_cache_slots) on a real model.

References alternate with fixed seeds. A request served from a saved prefix must
return the same PCM as the same request served while its prefix was still live
in the AR cache; the default setting must keep paying the full reference prefill.
"""

import argparse
import io
import json
import sys
import urllib.error
import urllib.request
import wave
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from server_test_utils import Server


def speech(server, body):
    request = urllib.request.Request(
        server.url + "/v1/audio/speech",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            with wave.open(io.BytesIO(response.read()), "rb") as wav:
                assert wav.getframerate() == 24000
                assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
                return wav.readframes(wav.getnframes()), None
    except urllib.error.HTTPError as error:
        return b"", json.loads(error.read())["error"]["message"]


def trace_ints(log, key):
    return [int(line.rsplit(" ", 1)[-1]) for line in log.splitlines() if f" {key} " in line]


def trace_count(log, key):
    return sum(1 for line in log.splitlines() if f" {key} " in line)


@contextmanager
def session(args, slots, out):
    model = {
        "id": "higgs",
        "family": "higgs_audio_tts",
        "task": "tts",
        "path": str(args.model.resolve()),
        "mode": "offline",
    }
    if slots is not None:
        model["session_options"] = {"higgs_audio_tts.reference_kv_cache_slots": str(slots)}

    def request(which, text=args.text, **options):
        body = {
            "model": "higgs",
            "input": text,
            "voice_ref": str(args.references[which].resolve()),
            "reference_text": args.reference_texts[which],
            "response_format": "wav",
            "options": {"seed": str(args.seed), "max_tokens": 512, **options},
        }
        return speech(server, body)

    with Server(args.server.resolve(), [model], args.backend, args.device, out, extra_args=("--log",)) as server:
        yield request, out / "server.log"


# A, A, B, B, A, B: the second A and B are live hits; the trailing A and B
# come back after the other reference was served.
ORDER = "AABBAB"
LIVE = "higgs_audio_tts.generator.reference_kv_cache_live"
RESTORED = "higgs_audio_tts.generator.reference_kv_cache_restored"
STARTS = "higgs_audio_tts.generator.prefill_start_step"


def run_sequence(args, slots, name, order=ORDER):
    out = args.out.resolve() / name
    with session(args, slots, out) as (request, log_path):
        results = [request(which) for which in order]
    log = log_path.read_text(encoding="utf-8", errors="replace")
    pcm = [pcm for pcm, _ in results]
    assert all(pcm for pcm, error in results if error is None), "empty PCM"
    return pcm, log


def check_saved_prefixes(args):
    pcm, log = run_sequence(args, 2, "slots-2")
    assert pcm[4] == pcm[1], "A served from a saved prefix differs from the live-prefix attempt"
    assert pcm[5] == pcm[3], "B served from a saved prefix differs from the live-prefix attempt"
    assert trace_ints(log, LIVE) == [0, 1, 0, 1, 0, 0], "live prefix hits"
    assert trace_ints(log, RESTORED) == [0, 0, 0, 0, 1, 1], (
        "saved prefixes restore only after the other reference was served"
    )
    assert trace_count(log, "higgs_audio_tts.generator.reference_kv_save_ms") == 2, "one save per miss"
    assert trace_count(log, "higgs_audio_tts.generator.reference_kv_restore_ms") == 2, "one restore per saved hit"
    starts = trace_ints(log, STARTS)
    assert len(starts) == 6 and starts[0] == 0 and starts[2] == 0 and all(s > 0 for s in starts[1:2] + starts[3:]), starts
    print("PASS: saved reference prefixes restore after another reference was served")


def check_default(args):
    pcm, log = run_sequence(args, None, "default")
    assert pcm[4] == pcm[0] and pcm[5] == pcm[2], "default setting must re-prefill a reference after another one"
    assert trace_ints(log, LIVE) == [0, 1, 0, 1, 0, 0], "live prefix hits"
    assert not any(trace_ints(log, RESTORED)), "no restored prefixes"
    assert not trace_count(log, "higgs_audio_tts.generator.reference_kv_save_ms"), "default setting keeps no copies"
    print("PASS: default setting keeps the previous single-reference behavior")


def check_disabled(args):
    pcm, log = run_sequence(args, 0, "slots-0", order="AA")
    assert pcm[1] == pcm[0], "disabled reuse re-prefills every request"
    assert not any(trace_ints(log, "higgs_audio_tts.generator.reference_kv_cache_hit")), "no prefix hits"
    print("PASS: reference_kv_cache_slots=0 recomputes the prompt KV every time")


def check_restore_after_rebuild(args):
    # A different max_tokens puts A in another KV capacity bucket, so the cache
    # is rebuilt before the request runs; the saved prefix must restore into it.
    out = args.out.resolve() / "rebuild"
    with session(args, 2, out) as (request, log_path):
        assert request("B")[0]
        assert request("A")[0]
        pcm, error = request("A", max_tokens=128)
        assert pcm and error is None, error
    log = log_path.read_text(encoding="utf-8", errors="replace")
    rebuilds = trace_ints(log, "higgs_audio_tts.generator.kv_cache_rebuild")
    assert rebuilds == [1, 1, 1] and trace_ints(log, RESTORED)[-1] == 1 and trace_ints(log, STARTS)[-1] > 0, (
        rebuilds, trace_ints(log, RESTORED), trace_ints(log, STARTS)
    )
    print("PASS: a saved prefix restores into a rebuilt KV cache")


def check_reuse_after_retry(args):
    # A token-limit error retries with a full prompt prefill; the reference's
    # prefix must be live again afterwards, like before this option existed.
    # Three identical requests (same text and max_tokens, so the same KV
    # bucket and no rebuild); only the middle one retries. The text needs more
    # than 50 tokens, so every attempt ends at the limit.
    out = args.out.resolve() / "retry"
    with session(args, 2, out) as (request, log_path):
        for retry in ("false", "true", "false"):
            pcm, error = request("A", max_tokens=50, retry_on_token_limit=retry)
            assert not pcm and error and "reached max_tokens (50) before EOC" in error, error
    log = log_path.read_text(encoding="utf-8", errors="replace")
    starts = trace_ints(log, STARTS)
    assert trace_ints(log, LIVE) == [0, 1, 0, 1] and starts[0] == 0 and starts[1] > 0 and starts[2] == 0 and starts[3] > 0, (
        trace_ints(log, LIVE), starts
    )
    assert trace_ints(log, RESTORED) == [0, 0, 0, 0], "no rebuild here: the retry path must not need a restore"
    assert trace_count(log, "higgs_audio_tts.generator.reference_kv_save_ms") == 1, "the retry must not save a second copy"
    assert trace_ints(log, "higgs_audio_tts.generator.retry_on_token_limit") == [1]
    print("PASS: the prefix is live again after a token-limit retry")


def check_eviction(args):
    pcm, log = run_sequence(args, 2, "eviction", order="ABCA")
    assert pcm[3] == pcm[0], "an evicted reference re-prefills and reproduces its first attempt"
    assert trace_ints(log, "higgs_audio_tts.generator.reference_kv_slots") == [1, 2, 2, 2], "two slots, LRU eviction"
    assert trace_ints(log, RESTORED) == [0, 0, 0, 0] and trace_ints(log, STARTS) == [0, 0, 0, 0], "A was evicted by C"
    print("PASS: the least recently used saved prefix is evicted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference-a", type=Path, default=Path("assets/resources/a.wav"))
    parser.add_argument("--reference-b", type=Path, default=Path("assets/resources/b.wav"))
    parser.add_argument("--reference-c", type=Path, default=Path("assets/resources/c.wav"))
    parser.add_argument(
        "--reference-text-b",
        default="Some call me nature. Others call me Mother Nature. I've been here for over 4.5 billion years. "
        "22,500 times longer than you.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--text", default="The garden closes at five. I will be there before noon.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.references = {"A": args.reference_a, "B": args.reference_b, "C": args.reference_c}
    args.reference_texts = {"A": "First reference transcript.", "B": args.reference_text_b, "C": "Third reference transcript."}
    check_saved_prefixes(args)
    check_default(args)
    check_disabled(args)
    check_restore_after_rebuild(args)
    check_reuse_after_retry(args)
    check_eviction(args)


if __name__ == "__main__":
    main()
