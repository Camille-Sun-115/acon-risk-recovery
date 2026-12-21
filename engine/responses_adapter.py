"""Keep ACON's model interface and measure every Responses API completion."""

import json
from time import monotonic
from pathlib import Path

import httpx

from chatgpt_signin import RESOURCE
from productive_agents.llm import BaseLLMModel


class PilotStopped(SystemExit):
    """Stop the experiment when a quota, model, or transport check fails."""


class TaskRejection(PilotStopped):
    """Explicit task-level service error. Keep diagnostics without request text."""
    def __init__(self, message, *, event=None, request_id=None, param=None):
        super().__init__(message)
        self.event = event
        self.request_id = request_id
        self.param = param if isinstance(param,str) and len(param)<100 else None


class InvalidPrompt(TaskRejection):
    """The service explicitly rejected this input."""
    reason = "invalid_prompt"


class InvalidResponse(TaskRejection):
    reason = "invalid_response"


REJECTIONS = {c.reason:c for c in (InvalidPrompt, InvalidResponse)}


class IncompleteStream(PilotStopped):
    """Only incomplete transport results, never explicit API refusals or quota errors."""
    def __init__(self, reason, events, started):
        self.reason = reason
        self.events = events
        self.elapsed = round(monotonic() - started, 2)
        super().__init__(f"Responses stream interrupted ({reason}, events={events}, elapsed={self.elapsed}s).")


class ResponsesModel(BaseLLMModel):
    def __init__(self, model, system_message, session, directory, role):
        super().__init__(model, system_message)
        self.session = session
        self.log = Path(directory) / "requests.jsonl"
        self.role = role

    def get_cost_breakdown(self):
        stats = self.get_token_usage_stats()
        input_cost = stats["total_input_tokens"] / 1_000_000
        output_cost = 5 * stats["total_output_tokens"] / 1_000_000
        return {**stats, "input_cost_usd": input_cost, "output_cost_usd": output_cost,
                "total_cost_usd": input_cost + output_cost}

    def generate(self, prompt, **_options):
        messages = [
            {**message, "role": "developer" if message["role"] == "system" else message["role"]}
            for message in self._build_messages(prompt)
        ]
        payload = {"model": self.model_name, "input": messages, "store": False,
                   "stream": True, "reasoning": {"effort": "low"}}
        if self.model_name.startswith("gpt-4"):
            payload.pop("reasoning")
            payload["temperature"] = 0
        final = None
        failure = None
        started = monotonic()
        events = 0
        try:
            with getattr(self.session, "client", httpx).stream("POST", f"{RESOURCE}/responses", headers=self.session.headers(),
                              json=payload, timeout=httpx.Timeout(180, connect=25)) as stream:
                request_id = getattr(stream,"headers",{}).get("x-request-id")
                if not isinstance(request_id,str):
                    request_id = None
                if not stream.is_success:
                    try:
                        details = json.loads(stream.read())["error"]
                        error = details.get("code")
                    except (ValueError, TypeError, KeyError, AttributeError):
                        error = None
                    if stream.status_code == 400 and error in REJECTIONS:
                        raise REJECTIONS[error](f"Responses HTTP 400 ({error}).",
                            event="http_400",request_id=request_id,param=details.get("param"))
                    raise PilotStopped(f"Responses HTTP {stream.status_code} ({error or 'no error code'}).")
                for line in stream.iter_lines():
                    # A stream can keep the socket alive indefinitely with heartbeat lines.
                    if not line.startswith("data:"):
                        if monotonic() - started >= 240:
                            raise IncompleteStream("stream_deadline", events, started)
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    if not data:
                        if monotonic() - started >= 240:
                            raise IncompleteStream("stream_deadline", events, started)
                        continue
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise IncompleteStream("invalid_event", events, started) from exc
                    events += 1
                    event_type = event.get("type")
                    if event_type == "response.completed":
                        final = event.get("response")
                        break
                    elif event_type in {"response.failed", "response.incomplete", "error"}:
                        final = event.get("response") or {}
                        details = final.get("error") or final.get("incomplete_details") or event.get("error") or event
                        failure = details.get("code") or details.get("reason") or event_type
                        break
                    if monotonic() - started >= 240:
                        raise IncompleteStream("stream_deadline", events, started)
        except (httpx.HTTPError, ValueError) as exc:
            raise PilotStopped(f"Responses request interrupted ({type(exc).__name__}).") from exc
        if not failure and not final:
            raise IncompleteStream("missing_result", events, started)
        usage = (final or {}).get("usage")
        valid_usage = isinstance(usage, dict) and all(
            type(usage.get(k)) is int and usage[k] >= 0 for k in ("input_tokens", "output_tokens")
        )
        if not failure and not valid_usage:
            raise IncompleteStream("missing_usage", events, started)
        if valid_usage:
            self._update_token_usage(usage["input_tokens"], usage["output_tokens"])
            record = {"role": self.role, "response_id": final.get("id"), "model": final.get("model"),
                      "status": final.get("status"), "usage": usage}
            with self.log.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
        if failure in REJECTIONS:
            raise REJECTIONS[failure](f"Responses request failed ({failure}).",
                event=event_type,request_id=request_id,param=details.get("param"))
        if failure:
            raise PilotStopped(f"Responses request did not complete with usage ({failure}).")
        text = "".join(part["text"] for item in final.get("output", []) if item["type"] == "message"
                       for part in item["content"] if part["type"] == "output_text")
        if not text.strip():
            raise PilotStopped("The model completed a request without usable text.")
        return text
