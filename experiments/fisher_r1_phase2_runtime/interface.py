"""Unchanged Phase I interface helpers, selected from the archived input artifact.

Parent author_helpers.py SHA256: 4bf8b1deb993c0d7370a6b600b9330b8efe2e7422b3c6c0c503007136fef0e91
Original authors: jmu27/FisherR1, commit 968dd38bea50102a313d7d36843aba564eabc33f.
No Phase I prompt, parser or R-session implementation is imported.
"""


def truncate_output(text, max_chars=2000):
    if len(text) <= max_chars:
        return text
    keep = max_chars // 2
    removed = len(text) - max_chars
    return f"{text[:keep]}\n\n... [truncated {removed} chars] ...\n\n{text[-keep:]}"


TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_r_code",
        "description": (
            "Execute R code with the task's dataset pre-loaded as `data`. "
            "Variables persist across calls. Use cat() or print() to see results."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "R code to execute; the dataset is available as `data`.",
                }
            },
            "required": ["code"],
        },
    },
}


def _restore_stop_tag(content):
    """Restore a stop string omitted by an OpenAI-compatible endpoint."""
    if content.count("<code>") > content.count("</code>"):
        return content + "</code>"
    if content.count("<answer>") > content.count("</answer>"):
        return content + "</answer>"
    return content


def _render_prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages,
        tools=[TOOL_SCHEMA],
        enable_thinking=False,
        add_generation_prompt=True,
        tokenize=False,
    )
