"""Durable task fields and the bounded, private MAF tool exchange window."""

from dataclasses import dataclass, field
import json
import re
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from studio_store import encode

TOOL_WINDOW_BYTES = 8 * 1024
TOOL_WINDOW_ROUNDS = 4


class TaskConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    max_seconds: float | None = Field(default=None, ge=.1, le=7200)
    notes: dict[str, str] = Field(default_factory=dict)


class TaskState(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    revision: int = 1
    goal: str = Field(max_length=2000)
    constraints: TaskConstraints = Field(default_factory=TaskConstraints)
    pending: str | None = None
    last_action: dict | None = None
    receipts: list[dict] = Field(default_factory=list)

    def changed(self, **fields):
        return TaskState.model_validate({**self.model_dump(), "revision": self.revision + 1, **fields})

    def view(self):
        return self.model_dump()


@dataclass(frozen=True)
class TaskCommand:
    kind: str
    value: str = ""
    key: str = ""
    seconds: float | None = None


_PREFIX = r"^(?:请)?(?:把)?"
_END = r"[。！!；;]*$"


def task_command(instruction):
    text = instruction.strip()
    if re.search(r"[？?]", text):
        return None
    new = re.fullmatch(_PREFIX + r"(?:新任务|另开任务|重新开始任务)(?:[：:\s]+(.+?))?" + _END, text, re.S)
    if new:
        return TaskCommand("new", (new[1] or "").strip())
    goal = re.fullmatch(_PREFIX + r"(?:(?:当前|本次)?任务(?:的)?)?目标\s*(?:改成|改为|换成|换为|[：:])[：:\s]*(.+?)" + _END, text, re.S)
    if goal:
        return TaskCommand("goal", goal[1].strip())
    cap = re.fullmatch(_PREFIX + r"(?:(?:(?:当前|本次)?任务(?:的)?)?(?:总时长(?:上限)?|时长上限)\s*"
                       r"(?:放宽到|收紧到|限制在|控制在|设为|改为|改成|最多|不超过)|(?:放宽到|收紧到))\s*"
                       r"(\d+(?:\.\d+)?)\s*秒(?:以内)?(?:[，,]\s*其他不变)?" + _END, text)
    if cap:
        return TaskCommand("cap", seconds=float(cap[1]))
    if re.fullmatch(_PREFIX + r"(?:取消|清除)(?:当前任务的)?(?:总时长(?:上限)?|时长上限)" + _END, text):
        return TaskCommand("cap")
    rule = re.fullmatch(r"^(?:当前任务|本次任务|任务)约束[：:\s]*([^=＝：:\n]{1,24})[=＝：:](.+?)" + _END, text, re.S)
    if rule:
        return TaskCommand("rule", rule[2].strip(), rule[1].strip())
    drop = re.fullmatch(r"^(?:取消|清除)(?:当前任务|本次任务|任务)约束[：:\s]*([^。；;]{1,24})" + _END, text)
    if drop:
        return TaskCommand("rule", "", drop[1].strip())
    if re.match(r"^(?:换(?:个|一个)?(?:任务|目标)|改找|另做|另外做|算了[，,]?\s*(?:改|换))", text):
        return TaskCommand("clarify")
    return None


def apply_task_command(task, command, *, first_goal=""):
    if command is None:
        return task or TaskState(id=uuid4().hex, goal=first_goal)
    if command.kind == "new":
        return TaskState(id=uuid4().hex, goal=command.value)
    if task is None:
        task = TaskState(id=uuid4().hex, goal="")
    if command.kind == "goal":
        return task.changed(goal=command.value, pending=None, last_action=None, receipts=[])
    constraints = task.constraints.model_dump()
    if command.kind == "cap":
        constraints["max_seconds"] = command.seconds
    elif command.kind == "rule":
        if not 1 <= len(command.key) <= 24:
            raise ValueError("任务约束需要一个有效名称")
        notes = constraints["notes"]
        if command.value:
            if len(command.value) > 240 or len(notes) >= 12 and command.key not in notes:
                raise ValueError("单条任务约束最多 240 字，最多设置 12 条")
            notes[command.key] = command.value
        else:
            notes.pop(command.key, None)
    else:
        raise ValueError("任务状态变更无效")
    return task.changed(constraints=constraints, pending=None)


def payload_bytes(value):
    return len(encode(value).encode("utf-8"))


def compact_tool_result(result):
    keep = ("ok", "revision", "message", "run_id", "error", "verdict", "refined", "range",
            "awaiting_user_confirmation", "next_before", "next_offset")
    receipt = {key: result[key][:240] if isinstance(result[key], str) else result[key]
               for key in keep if key in result and isinstance(result[key], (str, int, float, bool, type(None)))}
    for name in ("hits", "candidates", "items", "clips"):
        if isinstance(result.get(name), list):
            receipt[name] = [{k: item[k] for k in ("message_id", "candidate_id", "id", "start_seconds", "end_seconds") if k in item}
                             for item in result[name][:8] if isinstance(item, dict)]
    if isinstance(result.get("message_id"), str):
        receipt["message_id"] = result["message_id"]
    return {"omitted": True, "use_read_tools": True, "receipt": receipt}


_SNAPSHOT_TOOLS = {"read_timeline", "read_selection", "check_timeline"}


@dataclass
class ToolExchange:
    messages: list[dict]
    revision: int
    names: frozenset[str]
    rejected: bool = False


@dataclass
class ToolWindow:
    exchanges: list[ToolExchange] = field(default_factory=list)

    def messages(self):
        return [msg for exchange in self.exchanges for msg in exchange.messages]

    def append(self, assistant, ids, outputs, revision, *, rejected=False):
        results = [{"role": "tool", "tool_call_id": key, "content": encode(out)}
                   for key, out in zip(ids, outputs, strict=True)]
        exchange = ToolExchange([assistant, *results], revision,
                                frozenset(call["function"]["name"] for call in assistant["tool_calls"]), rejected)
        if payload_bytes(exchange.messages) > TOOL_WINDOW_BYTES:
            exchange.messages = [assistant, *[{**msg, "content": encode(compact_tool_result(out))}
                                             for msg, out in zip(results, outputs, strict=True)]]
        if payload_bytes(exchange.messages) > TOOL_WINDOW_BYTES:
            raise ValueError("最新工具交互超出预算，已有操作已保留，请分步继续")
        retained = []
        for prior in self.exchanges:
            calls = prior.messages[0]["tool_calls"]
            duplicate = len(calls) == len(ids) and all(a["function"] == b["function"]
                         for a, b in zip(calls, assistant["tool_calls"]))
            if prior.rejected or duplicate:
                continue
            if prior.revision != revision and prior.names & _SNAPSHOT_TOOLS:
                if prior.names <= _SNAPSHOT_TOOLS:
                    continue
                messages = [prior.messages[0], *[
                    {**message, "content": encode({"invalidated": True, "use_read_tools": True})}
                    if call["function"]["name"] in _SNAPSHOT_TOOLS else message
                    for call, message in zip(calls, prior.messages[1:], strict=True)]]
                prior = ToolExchange(messages, prior.revision, prior.names)
            retained.append(prior)
        self.exchanges = retained
        self.exchanges.append(exchange)
        while len(self.exchanges) > TOOL_WINDOW_ROUNDS or payload_bytes(self.messages()) > TOOL_WINDOW_BYTES:
            self.exchanges.pop(0)

    def keep_projection(self, messages):
        # The global request budget can further omit or compact exchanges.
        groups = []
        for msg in messages:
            if msg["role"] == "assistant":
                groups.append([msg])
            elif groups:
                groups[-1].append(msg)
        kept = []
        for group in groups:
            previous = next((item for item in self.exchanges if item.messages[0] is group[0]), None)
            if previous:
                kept.append(ToolExchange(group, previous.revision, previous.names, previous.rejected))
        self.exchanges = kept
