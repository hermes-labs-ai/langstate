"""Tool calls reach the summarizer and the check; an empty check says so."""

import http.server
import io
import json
import os
import threading
import urllib.request
from types import SimpleNamespace

import pytest

from langstate import adapters, compress, validate
from langstate.compress import _build_compression_prompt

PATH = "/srv/prod/customers.db"
CALL = "[ASSISTANT TOOL CALL 1]: delete_file "
TAIL = [
    message
    for i in range(6)
    for message in (
        {"role": "user", "content": f"question {i}"},
        {"role": "assistant", "content": f"answer {i}"},
    )
]


def _call(arguments, content=None, name="delete_file"):
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}
        ],
    }


def _history(call, **options):
    """Return the conversation the summarizer got and the scaffold message."""
    prompts = []

    def summarizer(prompt):
        prompts.append(prompt)
        return "- state"

    messages = [
        {"role": "user", "content": "clean up"},
        call,
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        *TAIL,
    ]
    options = {"include_tool_arguments": True, **options}
    result = compress(messages, preserve_recent=6, summarizer=summarizer, **options)
    assert result[1:] == TAIL
    return prompts[0].split("CONVERSATION TO COMPRESS:\n")[1], result[0]["content"]


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (_call('{"path":"/a"}'), CALL + '{"path":"/a"}'),
        (
            _call('{"path":"/a"}', content="Deleting it."),
            "[ASSISTANT]: Deleting it.\n" + CALL + '{"path":"/a"}',
        ),
        (
            _call("{}", content=[{"type": "text", "text": "Hi"}]),
            "[ASSISTANT]: [{'type': 'text', 'text': 'Hi'}]\n" + CALL + "{}",
        ),
        (_call('{"path": "/a'), CALL + '{"path": "/a'),
        (_call(""), CALL + "(no arguments)"),
        (_call(None), CALL + "(no arguments)"),
        (_call({"path": "/é"}), CALL + '{"path": "/é"}'),
        (
            {"role": "assistant", "function_call": {"name": "old", "arguments": "{}"}},
            "[ASSISTANT TOOL CALL 1]: old {}",
        ),
        (
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "custom", "custom": {"name": "sh", "input": "rm a"}},
                SimpleNamespace(function=SimpleNamespace(name="sdk", arguments='{"b":1}')),
            ]},
            '[ASSISTANT TOOL CALL 1]: sh rm a\n[ASSISTANT TOOL CALL 2]: sdk {"b":1}',
        ),
        ({"role": "assistant", "content": None}, "[ASSISTANT]: "),
        ({"role": "assistant", "content": None, "tool_calls": None}, "[ASSISTANT]: "),
    ],
)
def test_summarizer_gets_name_and_arguments(call, expected):
    history, scaffold = _history(call)
    answer = "[TOOL 1]: ok" if call.get("tool_calls") else "[TOOL]: ok"  # no ID to match
    assert history == f"[USER]: clean up\n{expected}\n{answer}"
    assert scaffold == "[SCAFFOLD STATE — compressed from 3 earlier messages]\n- state"


def test_left_out_arguments_are_named_and_reported_missing():
    call = _call(json.dumps({"path": PATH}))
    for option in (None, False):
        history, scaffold = _history(call, include_tool_arguments=option)
        assert CALL + "(arguments left out)\n" in history
        assert PATH not in history
        assert scaffold.splitlines()[1] == (
            "[Tool calls with details left out before this summary: 1]"
        )
        after = [{"role": "system", "content": scaffold}]
        assert validate([call], after, facts=[PATH]).dropped == [PATH]

    history, scaffold = _history(_call(""), include_tool_arguments=False)
    assert "(no arguments)" in history
    assert "left out" not in scaffold


@pytest.fixture
def request_sent(monkeypatch):
    """Run compress against stubbed HTTP; return the URL and whether the path was sent."""
    monkeypatch.setenv("OPENAI_API_KEY", "stub")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "stub")
    sent = []

    def open_url(_opener, request, _data=None, timeout=None):
        sent.append((request.full_url, PATH in request.data.decode()))
        return io.BytesIO(json.dumps({
            "message": {"content": "- state"},
            "choices": [{"message": {"content": "- state"}}],
            "content": [{"type": "text", "text": "- state"}],
        }).encode())

    monkeypatch.setattr("urllib.request.OpenerDirector.open", open_url)

    def run(**options):
        messages = [{"role": "user", "content": "clean"}, _call(json.dumps({"path": PATH})), *TAIL]
        compress(messages, preserve_recent=6, **options)
        return sent[-1]

    return run


def test_default_sends_arguments_only_to_the_built_in_local_summarizer(request_sent, monkeypatch):
    assert request_sent() == (adapters.OLLAMA_URL, True)
    assert request_sent(model="llama3.2")[1]
    assert not request_sent(include_tool_arguments=False)[1]
    for options in (
        {"ollama_url": "http://gpu.example:11434/api/chat"},
        {"model": "gpt-oss:120b-cloud"},
        {"model": "glm-5:Cloud"},
        {"summarizer": adapters.build("local")},
        {"summarizer": adapters.build("openai")},
        {"summarizer": adapters.build("anthropic")},
    ):
        assert not request_sent(**options)[1], options
        assert request_sent(**options, include_tool_arguments=True)[1], options

    # The adapter does not read OLLAMA_HOST, so the request stays local.
    monkeypatch.setenv("OLLAMA_HOST", "http://gpu.example:11434")
    assert request_sent() == (adapters.OLLAMA_URL, True)


@pytest.fixture
def server():
    """Start stub HTTP servers that record what they receive."""
    running = []

    def start():
        received = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"])).decode()
                received.append((self.path, PATH in body))
                answer = json.dumps({"message": {"content": "- state"}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *_args):
                pass

        httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        running.append(httpd)
        return f"http://localhost:{httpd.server_port}", received

    yield start
    for httpd in running:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.parametrize(
    "setting", ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "global opener"]
)
def test_default_address_is_reached_without_a_proxy(server, monkeypatch, setting):
    local, local_received = server()
    proxy, proxy_received = server()
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    opener = None
    if setting == "global opener":
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy}))
    else:
        monkeypatch.setenv(setting, proxy)
    monkeypatch.setattr("urllib.request._opener", opener)  # what install_opener sets
    monkeypatch.setattr(adapters, "OLLAMA_URL", f"{local}/api/chat")
    environment = dict(os.environ)
    messages = [{"role": "user", "content": "clean"}, _call(json.dumps({"path": PATH}))]

    def run(url):
        compress(messages, preserve_recent=0, min_turns_to_compress=1, ollama_url=url)

    run(f"{local}/api/chat")
    assert local_received == [("/api/chat", True)]
    assert proxy_received == []
    assert urllib.request._opener is opener
    assert dict(os.environ) == environment

    # Any other address keeps its route and gets no arguments.
    if not setting.lower().startswith("all"):  # urllib does not read ALL_PROXY
        run("http://gpu.example:11434/api/chat")
        assert proxy_received == [("http://gpu.example:11434/api/chat", False)]


def test_swapped_parallel_results_give_different_prompts():
    def history(first, second):
        prompts = []
        calls = _call("/a")["tool_calls"] + _call("/b")["tool_calls"]
        calls[1]["id"] = "c2"
        compress(
            [
                {"role": "user", "content": "check both"},
                {"role": "assistant", "content": None, "tool_calls": calls},
                {"role": "tool", "tool_call_id": first, "content": "ok"},
                {"role": "tool", "tool_call_id": second, "content": "denied"},
            ],
            preserve_recent=0,
            min_turns_to_compress=1,
            summarizer=lambda prompt: prompts.append(prompt) or "- state",
        )
        return prompts[0]

    assert history("c1", "c2").endswith("[TOOL 1]: ok\n[TOOL 2]: denied")
    assert history("c1", "c2") != history("c2", "c1")
    assert history(None, None).endswith("[TOOL]: ok\n[TOOL]: denied")


def test_whitespace_in_free_form_input_is_kept_and_counted():
    def custom(text):
        call = {"id": "c1", "type": "custom", "custom": {"name": "write", "input": text}}
        return _history({"role": "assistant", "content": None, "tool_calls": [call]})

    history, scaffold = custom("  indented\n")
    assert "write   indented\n\n[TOOL 1]" in history
    assert "left out" not in scaffold
    history, scaffold = custom(" " * 2001 + "indented")
    assert "[... 9 characters left out here ...]" in history
    assert "left out" in scaffold


def test_calls_of_one_message_share_a_limit():
    call = _call("z" * 2000)
    call["tool_calls"] *= 16
    history, scaffold = _history(call)
    assert history.count("z") == 8000
    assert history.count("[... 1500 characters left out here ...]") == 16
    assert "left out" in scaffold


def test_long_arguments_are_cut_visibly():
    at_limit, scaffold = _history(_call("x" * 2000))
    assert "x" * 2000 in at_limit
    assert "left out" not in scaffold

    history, scaffold = _history(_call("a" * 1500 + "b" * 3000 + "c" * 500))
    assert f"{'a' * 1500} [... 3000 characters left out here ...] {'c' * 500}\n" in history
    assert "b" not in history.split("delete_file ")[1].split(" [...")[0]
    assert scaffold.splitlines()[1:] == [
        "[Tool calls with details left out before this summary: 1]",
        "- state",
    ]


@pytest.mark.parametrize(
    ("arguments", "fact"),
    [
        (json.dumps({"path": PATH}), PATH),
        (json.dumps({"path": PATH}), "delete_file"),
        (json.dumps({"edits": [{"path": "C:\\Users\\dana"}]}), "C:\\Users\\dana"),
        (json.dumps({"text": "first\nkeep the bucket"}), "keep the bucket"),
        (json.dumps({"city": "Bogotá"}), "Bogotá"),
        ('{"limit":4000.50,"force":true}', "4000.50"),
        ('{"limit":4000.50,"force":true}', "true"),
        ('{"path":"/a","path":"/b"}', "/a"),
        ('{"path": "/srv/a', "/srv/a"),
        ("[" * 200_000, "delete_file"),
        ({"path": PATH}, PATH),
    ],
)
def test_check_finds_tool_calls_in_an_unchanged_chat(arguments, fact):
    chat = [_call(arguments)]
    assert validate(chat, chat, facts=[fact]).survived == [fact]
    assert validate(chat, [{"role": "system", "content": "- state"}], facts=[fact]).dropped == [
        fact
    ]


@pytest.mark.parametrize(
    "calls",
    [
        ['{"never":"delete"}'],
        ['{"note":"never","delete":true}'],
        ['{"a":"never","b":"delete"}'],
        ['{"a":["never","delete"]}'],
        ['{"a":[["never"],{"b":{"delete":1}}]}'],
        ['"never"', '"delete"'],
        ["never", "delete"],
        ['{"a":"never "}', '{"b":" delete"}'],
    ],
)
def test_check_does_not_join_separate_fields(calls):
    after = [_call(arguments, name="log") for arguments in calls]
    assert validate([], after, facts=["never delete"]).dropped == ["never delete"]
    parallel = _call("")
    parallel["tool_calls"] = [call["tool_calls"][0] for call in after]
    assert validate([], [parallel], facts=["never delete"]).dropped == ["never delete"]


def test_check_does_not_join_content_names_and_arguments():
    for after in (
        [_call('"delete"', content="never")],
        [_call("delete", content="never", name="")],
        [_call("", content="never", name="delete")],
        [_call("delete", name="never")],
        [_call('"never"'), {"role": "tool", "content": "delete"}],
    ):
        assert validate([], after, facts=["never delete"]).dropped == ["never delete"]


def test_automatic_facts_do_not_join_separate_fields():
    chat = [_call('{"a":"Hermes","b":"Labs"}', name="Read")]
    receipt = validate(chat, chat)
    assert sorted(receipt.survived) == ["Hermes", "Labs", "Read"]
    assert receipt.ok


def test_automatic_facts_and_size_include_arguments():
    chat = [_call(json.dumps({"note": "Bogot\u00e1, move to EKS"}))]
    receipt = validate(chat, [{"role": "system", "content": "- state"}])
    assert receipt.dropped == ["EKS"]
    assert receipt.tokens_before > receipt.tokens_after > 0
    assert validate(chat, chat).ok


def test_check_without_facts_says_nothing_was_checked():
    before = [{"role": "user", "content": "never delete the staging bucket"}]
    after = [{"role": "system", "content": "delete the staging bucket"}]
    receipt = validate(before, after)
    assert receipt.summary() == "Nothing was checked: no facts to look for · 14% smaller"
    assert (receipt.total, receipt.ok, receipt.survival_rate) == (0, True, 1.0)


def _size(text):
    return len(text.encode()) + 2 * sum(map(str.isdigit, text))


def _prompt(monkeypatch, messages, **options):
    prompts = []
    monkeypatch.setattr(
        adapters, "ollama", lambda **_: lambda prompt: prompts.append(prompt) or "- state"
    )
    result = compress(messages, preserve_recent=0, min_turns_to_compress=1, **options)
    return prompts[0], result[0]["content"]


def _writes(count, text, name="write"):
    messages = [{"role": "user", "content": "Never delete the ledger."}]
    for i in range(count):
        call_id = f"call_{i:024}"
        call = _call(json.dumps({"path": f"/f{i}.py", "text": text}, ensure_ascii=False), name=name)
        call["tool_calls"][0]["id"] = call_id
        messages += [call, {"role": "tool", "tool_call_id": call_id, "content": "ok"}]
    return messages


@pytest.mark.parametrize("count", [1, 10, 60, 135, 190, 245, 400])
@pytest.mark.parametrize("unit", ["x = 1; ", "8271930465", "ห้ามลบ ", "\\u4f60"])
@pytest.mark.parametrize("name", ["w", "mcp__server__write_a_file"])
def test_calls_never_push_the_prompt_over_its_limit(monkeypatch, count, unit, name):
    messages = _writes(count, (unit * 300)[:900], name)
    # What 0.2.6 sent: one line per message, and nothing about the calls.
    before = _size(_build_compression_prompt(
        "\n".join(f"[{m['role'].upper()}]: {m['content']}" for m in messages)
    ))
    for options in ({}, {"include_tool_arguments": False}, {"summarizer": None}):
        prompt, scaffold = _prompt(monkeypatch, messages, **options)
        assert _size(prompt) <= max(before, 6000)
        assert "Never delete the ledger." in prompt
        incomplete = count - prompt.count("/f")
        assert (f"before this summary: {incomplete}]" in scaffold) == bool(incomplete)
    prompt, scaffold = _prompt(monkeypatch, messages, include_tool_arguments=True)
    assert prompt.count("/f") == count
    assert "left out" not in scaffold


def test_newest_calls_are_described_first(monkeypatch):
    prompt, _ = _prompt(monkeypatch, _writes(100, "x" * 900))
    history = prompt.split("CONVERSATION TO COMPRESS:\n")[1].splitlines()
    assert history[:3] == ["[USER]: Never delete the ledger.", "[ASSISTANT]: call", "[TOOL]: ok"]
    assert history[-1] == "[TOOL 100]: ok"
    assert "/f99.py" in history[-2]
    kinds = [
        2 if "/f" in line else "left out" in line for line in history if "ASSISTANT" in line
    ]
    assert kinds == sorted(kinds)
    assert set(kinds) == {0, 1, 2}


def test_check_reads_free_form_input_as_text():
    call = {"id": "c1", "type": "custom", "custom": {"name": "write", "input": '"alpha\\nbeta"'}}
    chat = [{"role": "assistant", "content": None, "tool_calls": [call]}]
    assert validate(chat, chat, facts=["alpha beta"]).dropped == ["alpha beta"]
    assert validate(chat, chat, facts=["alpha\\nbeta"]).ok
    assert validate(chat, chat, facts=["write\0" + '"alpha']).dropped
