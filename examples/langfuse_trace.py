"""Compare two prompts and the work of compressing one synthetic chat."""

import argparse
import json
import os

from langfuse import Langfuse
from ollama import Client
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from langstate import compress, validate

MODEL = "qwen2.5:1.5b"
FACTS = ["Kestrel", "May 5", "$4,000"]


def conversation():
    messages = [{"role": "system", "content": "Help plan a fictional launch."}]
    for user, assistant in [
        (
            "Use Kestrel as the project name. Keep the preview private until we have approval.",
            "I'll use the project name on the internal checklist and hold public invitations.",
        ),
        (
            "Launch on May 5. That's the fixed date even if the artwork isn't ready.",
            "I'll plan around that date and use text alone if the artwork arrives late.",
        ),
        (
            "Cap spending at $4,000 including production, shipping and any extra design work.",
            "I'll treat that as a hard limit and flag any quote that exceeds it.",
        ),
        ("Should we print invitations?", "Email will be cheaper and faster."),
        ("What about reminders?", "Schedule one a day before launch."),
        ("Keep the subject short.", "I'll use a three-word subject."),
    ]:
        messages.extend(
            [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ]
        )
    messages.append(
        {"role": "user", "content": "Give the project, date and budget in one line."}
    )
    return messages


def compare(client):
    model = Client(host="http://127.0.0.1:11434", timeout=180)
    usage = {}

    def generate(name, messages):
        with client.start_as_current_observation(
            as_type="generation", name=name, model=MODEL, input=messages
        ) as generation:
            result = model.chat(
                model=MODEL,
                messages=messages,
                options={"temperature": 0, "num_predict": 256},
            )
            text = result.message.content
            if not text or result.done_reason != "stop":
                raise RuntimeError("Expected a complete Ollama answer")
            if result.prompt_eval_count is None or result.eval_count is None:
                raise RuntimeError("Missing Ollama usage")
            usage[name] = {
                "input": result.prompt_eval_count,
                "output": result.eval_count,
            }
            generation.update(output=text, usage_details=usage[name])
            return text

    before = conversation()
    with client.start_as_current_observation(
        as_type="span", name="langstate-synthetic"
    ) as root:
        baseline = generate("original", before)

        def summarize(prompt):
            return generate("summarize", [{"role": "user", "content": prompt}])

        after = compress(before, summarizer=summarize)
        receipt = validate(before, after, facts=FACTS)
        answer = generate("compressed", after)
        report = {
            "scaffold": after[1]["content"],
            "survived": receipt.survived,
            "dropped": receipt.dropped,
            "original_answer": baseline,
            "compressed_answer": answer,
            "ollama_tokens": usage,
        }
        root.update(output=report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--send", action="store_true", help="Export to your Langfuse project"
    )
    args = parser.parse_args()
    if args.send:
        client = Langfuse(
            public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
            secret_key=os.environ["LANGFUSE_SECRET_KEY"],
            base_url=os.environ["LANGFUSE_BASE_URL"],
        )
    else:
        client = Langfuse(
            public_key="local-demo",
            secret_key="local-demo",
            base_url="http://127.0.0.1:1",
            span_exporter=InMemorySpanExporter(),
        )
    try:
        print(json.dumps(compare(client), indent=2, ensure_ascii=False))
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
