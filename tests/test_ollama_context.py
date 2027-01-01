"""The built-in Ollama request never lets a chat be shortened silently."""

import http.server
import io
import json
import re
import threading
import time

import pytest

from langstate import adapters, compress, validate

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
        refuse_all = False
        version_requests = 0
        version = "0.40.25"

        def do_GET(self):
            assert self.path == "/api/version"
            Stub.version_requests += 1
            if Stub.version == "not HTTP":
                self.wfile.write(b"broken\r\n\r\n")
                return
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
            elif Stub.refuse_all or (size >= context and Stub.version != "0.12.5"):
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


@pytest.mark.parametrize("version", ["0.12.5", "0.9.0", "dev", "0.40.25 garbage", "0.40.25\n", "0.40", 1, "not HTTP", None])
@pytest.mark.parametrize("size", [100, 6000, 50_000])
def test_old_or_unknown_server_gets_a_warning(ollama, version, size):
    ollama.version = version
    assert "cannot confirm that Ollama read the whole chat" in _scaffold(size)


@pytest.mark.parametrize("version", ["0.12.6", "0.12.6-rc0", "0.40.25-rc12", "1.0.0"])
def test_new_server_gets_no_warning(ollama, version):
    ollama.version = version
    assert "cannot confirm" not in _scaffold(20_000)


@pytest.mark.parametrize("version", ["0.40.25", "0.12.5", None])
def test_version_is_asked_once_per_adapter(ollama, version):
    ollama.version = version
    summarize = adapters.ollama(url=adapters.OLLAMA_URL)
    first, second = summarize("A chat."), summarize("Another chat.")
    assert first == second
    assert ("cannot confirm" in first) == (version != "0.40.25")
    assert ollama.version_requests == 1


def test_chat_slightly_over_a_large_default_keeps_most_of_it(ollama):
    ollama.default = 131072
    scaffold = _scaffold(4 * 132_000)
    left, total = map(int, re.search(r"(\d+) of (\d+) characters", scaffold).groups())
    assert left / total < 0.26
    assert _contexts(ollama) == [16384, None, None]
    assert _whole(ollama.requests[-1])


def test_same_length_is_tried_at_the_larger_default_first(ollama):
    ollama.default = 20480
    ollama.rate = 1.75
    summary = adapters.ollama(url=adapters.OLLAMA_URL, num_predict=1000)("x" * 42_000)
    assert "10500 of 42000 characters" in summary  # 31,500 kept, not 15,750
    assert _contexts(ollama) == [16384, None, None]


def test_error_is_true_when_only_the_answer_does_not_fit(ollama):
    ollama.rate = 0.4
    ollama.words = 600
    with pytest.raises(RuntimeError, match="prompt and the answer together do not fit.*Increase num_ctx"):
        adapters.ollama(url=adapters.OLLAMA_URL, num_ctx=1024)("x" * 200)
    assert len(ollama.requests) == 1


def test_small_default_does_not_shorten_more_than_needed(ollama):
    left = int(re.search(r"(\d+) of \d+ characters", _scaffold(100_000))[1])
    assert 100_000 - left > 30_000  # 16,384 tokens hold more than the default of 4,096
    assert _contexts(ollama) == [16384, None, None, None, 16384]


@pytest.mark.parametrize(("options", "most"), [({}, 14), ({"num_ctx": 2048}, 9), ({"num_ctx": 1_000_000}, 9)])
@pytest.mark.parametrize("rate", [0.0001, 4])
def test_number_of_requests_is_bounded(ollama, options, most, rate):
    ollama.rate = rate
    ollama.refuse_all = True
    with pytest.raises(RuntimeError, match="Increase num_ctx"):
        _scaffold(20_000_000, **options)
    assert 1 < len(ollama.requests) <= most


@pytest.mark.parametrize("num_predict", [-1, -2])
def test_unlimited_answer_gets_half_the_context(ollama, num_predict):
    for num_ctx, limit in ((None, 8192), (4096, 2048)):
        adapters.ollama(url=adapters.OLLAMA_URL, num_predict=num_predict, num_ctx=num_ctx)("A chat.")
        assert ollama.requests[-1]["options"]["num_predict"] == limit


def test_memory_error_names_the_way_out(ollama):
    ollama.error = 500
    with pytest.raises(adapters.AdapterUnavailable, match="HTTP 500.*smaller num_ctx"):
        _scaffold(100)


@pytest.mark.parametrize(("options", "limit"), [({"num_ctx": 4096}, "num_ctx"), ({}, "num_predict")])
def test_empty_answer_names_the_limit_that_cut_it(ollama, options, limit):
    ollama.silent = True
    with pytest.raises(RuntimeError, match=f"empty content. Increase {limit}"):
        _scaffold(100, **options)


@pytest.mark.parametrize(("options", "limit"), [
    ({"num_predict": -1}, "num_ctx"),
    ({"num_predict": -2}, "num_ctx"),
    ({"num_predict": -1, "num_ctx": 4096}, "num_ctx"),
    ({"num_predict": -2, "num_ctx": 4096}, "num_ctx"),
    ({"num_predict": 2048, "num_ctx": 4096}, "num_ctx"),
    ({"num_predict": 2047, "num_ctx": 4096}, "num_predict"),
    ({"num_predict": 20_000}, "num_predict"),
])
def test_empty_answer_names_the_setting_that_helps(ollama, options, limit):
    ollama.silent = True
    with pytest.raises(RuntimeError, match=f"empty content. Increase {limit}"):
        adapters.ollama(url=adapters.OLLAMA_URL, **options)("A chat.")
    before = ollama.requests[-1]["options"]["num_predict"]
    if options.get("num_predict") == 2048:
        return  # both settings are at the limit, and num_ctx has to grow first
    with pytest.raises(RuntimeError):
        adapters.ollama(url=adapters.OLLAMA_URL, **options | {limit: 50_000})("A chat.")
    assert ollama.requests[-1]["options"]["num_predict"] > before  # following the advice helps


HEADER = "[SCAFFOLD STATE — compressed from 7 earlier messages]\n"
NOTE_FACTS = [
    ("cut off", "4096"),
    ("cut off", "incomplete"),
    ("unconfirmed", "0.12.6"),
    ("unconfirmed", "Ollama"),
    ("unconfirmed", "LangState"),
    ("left out", "{left}"),
    ("left out", "{total}"),
    ("left out", "Rules"),
]


def _noted(stub, note):
    """A scaffold from the built-in summarizer that starts with this note."""
    if note == "cut off":
        stub.words = 5000
        return _scaffold(100, num_ctx=8192)
    if note == "unconfirmed":
        stub.version = None
        return _scaffold(100)
    return _scaffold(100_000)


@pytest.mark.parametrize(("note", "fact"), NOTE_FACTS)
def test_fact_only_in_a_note_is_dropped(ollama, note, fact):
    scaffold = _noted(ollama, note)
    if "{" in fact:
        left, total = re.search(r"(\d+) of (\d+) characters", scaffold).groups()
        fact = fact.format(left=left, total=total)
    assert fact in scaffold
    chat = [{"role": "user", "content": f"remember {fact}."}]
    after = [{"role": "system", "content": scaffold}]
    assert validate(chat, after, facts=[fact]).dropped == [fact]
    found = validate(chat, after)
    if fact in found.facts_checked:
        assert fact in found.dropped
    else:
        assert fact in ("incomplete", "0.12.6", "LangState")  # not found automatically
    kept = [{"role": "system", "content": f"{scaffold}\n- {fact} matters"}]
    assert validate(chat, kept, facts=[fact]).ok


def test_gap_marker_repeated_by_the_model_is_not_a_fact():
    text = f"{HEADER}- state\n[... 8000 characters left out here ...]\n- more"
    after = [{"role": "system", "content": text}]
    assert validate([], after, facts=["8000"]).dropped == ["8000"]
    assert validate([], after, facts=["state", "more"]).ok


@pytest.mark.parametrize("text", [
    "[Port 8000 is used by Ollama]",
    "[This summary was cut off after 8000 tokens",
    "[This summary was cut off after about 8000 tokens and is incomplete]",
    "[The chat was too long for the model: port 8000, Ollama]",
])
def test_own_text_in_brackets_is_still_read(text):
    for after in ({"role": "user", "content": text}, {"role": "system", "content": HEADER + text}):
        assert validate([], [after], facts=["8000"]).ok


def test_text_around_a_note_is_not_joined():
    note = adapters._CUT_OFF_NOTE % 8000
    after = [{"role": "system", "content": f"{HEADER}Acme\n{note}\nCorp"}]
    assert validate([], after, facts=["Acme Corp", "Acme", "Corp"]).dropped == ["Acme Corp"]


def test_unchanged_chat_with_an_earlier_note_is_ok(ollama):
    ollama.version = None
    chat = [{"role": "system", "content": _scaffold(100)}, {"role": "user", "content": "Ask Dana."}]
    receipt = validate(chat, chat)
    assert receipt.ok
    assert "Ollama" not in receipt.facts_checked


QUOTE = "[This summary was cut off after 4096 tokens and is incomplete]"


@pytest.mark.parametrize("message", [
    {"role": "user", "content": f"Why does it say {QUOTE}?"},
    {"role": "user", "content": HEADER + QUOTE},
    {"role": "assistant", "content": HEADER + QUOTE},
    {"role": "system", "content": QUOTE},
    {"role": "system", "content": f"Quote: {HEADER}{QUOTE}"},
    {"role": "system", "content": f"[SCAFFOLD STATE]\n{QUOTE}"},
    {"role": "system", "content": [{"type": "text", "text": HEADER + QUOTE}]},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "a", "function": {"name": "log", "arguments": json.dumps({"text": HEADER + QUOTE})}},
    ]},
], ids=["quote", "user", "assistant", "no header", "header later", "other header", "parts", "tool"])
def test_note_outside_a_scaffold_is_read_word_for_word(message):
    receipt = validate([message], [message])
    assert receipt.ok
    assert "4096" in receipt.survived
    assert validate([message], [message], facts=["4096", QUOTE]).ok
    assert validate([message], [], facts=["4096"]).dropped == ["4096"]


def test_second_compression_keeps_the_first_note_out_of_the_receipt():
    def scaffold(chat, summary):
        return compress(chat, preserve_recent=0, min_turns_to_compress=1, summarizer=lambda _: summary)

    once = scaffold([{"role": "user", "content": "Ask Dana about 7431."}], f"{QUOTE}\n- Dana, 7431")
    chat = [*once, {"role": "user", "content": "The limit is 4096."}]
    twice = scaffold(chat, "- a limit")
    assert twice[0] == once[0]
    receipt = validate(chat, twice)
    assert {"Dana", "7431"} <= set(receipt.survived)
    assert "4096" in receipt.dropped  # it stands only in the note now
    assert validate(once, twice).ok
    assert "4096" not in validate(once, twice).facts_checked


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
