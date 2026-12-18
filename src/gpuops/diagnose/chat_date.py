"""One fixed date in the diagnoser's chat template.

Llama 3.2's chat template writes "Today Date: <today>" into the system turn, from
the clock of whatever machine renders the prompt. So a model trained on Tuesday
saw a slightly different prompt from the one Ollama builds on Friday, and the
answers drifted with the calendar. Training, evaluation and the Ollama Modelfile
now all use one date. The template only calls the clock when `date_string` is
unset, so setting it at the top of the template is enough; templates that never
mention the date are left as they render today.
"""

from __future__ import annotations

from typing import Any

# The date in deploy/ollama/Modelfile's "Today Date" line. Change both together.
PROMPT_DATE = "17 Dec 2026"


def _pin_line(date: str) -> str:
    return '{%- set date_string = "' + date + '" -%}\n'


def pin_chat_date(tokenizer: Any, date: str = PROMPT_DATE) -> bool:
    """Make the tokenizer's chat template render `date` as today. Returns True if it changed.

    Safe to call twice: a template already pinned to `date` is left alone, and one pinned to
    another date is re-pinned.
    """
    if any(c in date for c in '"\\{}%'):
        raise ValueError(f"not a plain date: {date!r}")
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or "date_string" not in template:
        return False
    line = _pin_line(date)
    if template.startswith(line):
        return False
    if template.startswith('{%- set date_string = "'):
        template = template.split("\n", 1)[1] if "\n" in template else ""
    tokenizer.chat_template = line + template
    return True
