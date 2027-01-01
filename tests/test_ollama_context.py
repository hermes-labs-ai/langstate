"""The built-in Ollama request never lets a chat be shortened silently."""

import http.server
import io
import json
import re
import threading
import time

import pytest

from langstate import adapters, compress

RULE = "Never delete the ledger PELICAN-7431."


@pytest.fixture
def ollama(monkeypatch):
    """A stub that counts ``rate`` bytes as one token and refuses like Ollama 0.40."""
    # A proxy setting of the machine that runs the tests must not matter.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    class Stub(http.server.BaseHTTPRequestHandler):
        rate = 4
        default = 4096
        words = 300  # tokens the model wants to answer
        error = None
        delay = 0
        silent = False
        version = "0.40.25"

        def do_GET(self):
            assert self.path == "/api/version"
            self.answer(200, {"version": Stub.version} if Stub.version else {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            Stub.requests.append(body)
            time.sleep(Stub.delay)
            context = body["options"].get("num_ctx", Stub.default)
            size = sum(len(m["content"].encode()) for m in body["messages"]) // Stub.rate + 20
            status, reply = 200, {}
            if Stub.error:
                status, reply = Stub.error, {"error": "model not found"}
            elif Stub.silent:
                reply = {"message": {"content": ""}, "done_reason": "length"}
            elif size >= context and Stub.version != "0.12.5":
                assert body["truncate"] is False
                assert body["shift"] is False
                status = 400
                reply = {"error": "the prompt is longer than the context length currently available"}
            else:
                room = min(max(context - size, 400), body["options"]["num_predict"])
                reply = {
                    "message": {"content": "- state"},
                    "done_reason": "stop" if Stub.words <= room else "length",
                    "eval_count": min(Stub.words, room),
                }
            self.answer(status, reply)

        def answer(self, status, reply):
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    Stub.requests = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(adapters, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}/api/chat")
    yield Stub
    server.shutdown()
    server.server_close()


def _scaffold(size, **options):
    messages = [{"role": "user", "content": RULE}, {"role": "assistant", "content": "x" * size}]
    messages.append({"role": "user", "content": "The newest request."})
    result = compress(
        messages, preserve_recent=0, min_turns_to_compress=1, ollama_url=adapters.OLLAMA_URL, **options
    )
    return result[0]["content"]


def _contexts(stub):
    return [r["options"].get("num_ctx") for r in stub.requests]


def _whole(request):
    text = request["messages"][1]["content"]
    return RULE in text and "The newest request." in text


@pytest.mark.parametrize("rate", [1, 4])
def test_context_holds_every_token_and_the_answer(ollama, rate):
    ollama.rate = rate
    ollama.words = 7000
    assert "too long" not in _scaffold(6000)
    assert _contexts(ollama) == [16384]
    assert _whole(ollama.requests[0])


def test_short_chat_asks_for_less(ollama):
    _scaffold(100)
    assert _contexts(ollama) == [12288]


def test_larger_server_default_is_tried_before_anything_is_left_out(ollama):
    ollama.default = 131072
    assert "too long" not in _scaffold(200_000)
    assert _contexts(ollama) == [16384, None]


def test_full_context_during_the_answer_counts_as_not_fitting(ollama):
    ollama.default = 32768
    ollama.words = 5000
    assert "too long" not in _scaffold(50_000)  # 12,500 tokens: room for 3,800 more
    assert _contexts(ollama) == [16384, None]


@pytest.mark.parametrize("options", [{}, {"num_ctx": 2048}, {"num_ctx": 32768}])
@pytest.mark.parametrize("rate", [1, 4])
def test_what_does_not_fit_is_left_out_visibly(ollama, options, rate):
    ollama.rate = rate
    scaffold = _scaffold(400_000, **options)
    left = re.search(r"too long for the model: (\d+) of \d+ characters, all from its middle", scaffold)[1]
    last = ollama.requests[-1]
    assert f"[... {left} characters left out here ...]" in last["messages"][1]["content"]
    assert _whole(last)
    assert last["options"]["num_ctx"] == options.get("num_ctx", 16384)
    assert scaffold.endswith("- state")


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_other_providers_get_the_same_request_as_before(monkeypatch, name):
    sent = []

    def fake_urlopen(request, timeout):
        sent.append((request.full_url, json.loads(request.data), timeout))
        reply = {"choices": [{"message": {"content": "s"}}], "content": [{"type": "text", "text": "s"}]}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setenv(f"{name.upper()}_API_KEY", "test-key")
    monkeypatch.setattr(adapters.urllib.request, "urlopen", fake_urlopen)
    chat = [{"role": "user", "content": RULE + "x" * 200_000}]
    for options in ({}, {"num_ctx": 2048}):
        compress(chat, preserve_recent=0, min_turns_to_compress=1, summarizer=adapters.build(name), **options)
    (url, body, _), second = sent
    assert second == sent[0]
    assert name in url
    assert body["messages"][-1]["content"].endswith("x" * 200_000)
    assert not {"options", "num_ctx", "truncate", "shift"} & body.keys()


def test_own_summarizer_gets_the_whole_chat_and_no_ollama_request(ollama):
    prompts = []
    chat = [{"role": "user", "content": RULE + "x" * 200_000}]
    result = compress(
        chat, preserve_recent=0, min_turns_to_compress=1, summarizer=lambda p: prompts.append(p) or "own"
    )
    assert prompts[0].endswith("x" * 200_000)
    assert result[0]["content"].endswith("messages]\nown")
    assert not ollama.requests


def test_own_size_is_used_as_given(ollama):
    _scaffold(100, num_ctx=65536)
    assert _contexts(ollama) == [65536]


def test_own_size_leaves_half_for_the_chat(ollama):
    _scaffold(100, num_ctx=4096)
    assert ollama.requests[0]["options"]["num_predict"] == 2048


@pytest.mark.parametrize("version", ["0.12.5", None])
def test_old_or_unknown_server_gets_a_warning_only_if_it_may_have_cut(ollama, version):
    ollama.version = version
    assert "may have dropped" not in _scaffold(6000)  # fits whatever a token is
    assert "may have dropped the oldest messages" in _scaffold(50_000)


def test_new_server_gets_no_warning(ollama):
    assert "may have dropped" not in _scaffold(20_000)


def test_memory_error_names_the_way_out(ollama):
    ollama.error = 500
    with pytest.raises(adapters.AdapterUnavailable, match="HTTP 500.*smaller num_ctx"):
        _scaffold(100)


@pytest.mark.parametrize(("options", "limit"), [({"num_ctx": 4096}, "num_ctx"), ({}, "num_predict")])
def test_empty_answer_names_the_limit_that_cut_it(ollama, options, limit):
    ollama.silent = True
    with pytest.raises(RuntimeError, match=f"empty content. Increase {limit}"):
        _scaffold(100, **options)


def test_summary_cut_off_at_the_answer_limit_says_so(ollama):
    ollama.words = 5000
    assert "cut off after 4096 tokens and is incomplete]\n- state" in _scaffold(100, num_ctx=8192)
    assert "cut off" not in _scaffold(100)


def test_larger_answer_gets_a_larger_context(ollama):
    adapters.ollama(url=adapters.OLLAMA_URL, num_predict=16000)("A chat. " * 1000)
    options = ollama.requests[0]["options"]
    assert (options["num_predict"], options["num_ctx"]) == (16000, 24576)


def test_slow_answer_is_not_called_unreachable(ollama):
    ollama.delay = 1
    summarize = adapters.ollama(url=adapters.OLLAMA_URL, timeout=0.2)
    with pytest.raises(adapters.AdapterUnavailable, match="within 0.2 seconds.*smaller num_ctx"):
        summarize("A chat.")


def test_other_errors_are_not_retried(ollama):
    ollama.error = 404
    with pytest.raises(adapters.AdapterUnavailable, match="HTTP 404.*model not found"):
        _scaffold(100)
    assert len(ollama.requests) == 1


def test_server_that_refuses_everything_is_an_error(ollama):
    ollama.rate = 0.01
    with pytest.raises(RuntimeError, match="Increase num_ctx"):
        _scaffold(5000)


@pytest.mark.parametrize("num_ctx", [0, -1, 512, True, "8192", 8192.0])
def test_unusable_size_is_rejected(num_ctx):
    with pytest.raises(ValueError, match="num_ctx"):
        adapters.ollama(num_ctx=num_ctx)
