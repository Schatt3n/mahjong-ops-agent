"""记录、持久化并校验 Agent 全链路追踪事件。"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import now


@dataclass(slots=True)
class TraceEvent:
    """单条结构化追踪事件，使用 trace_id 串联一次端到端处理。"""

    trace_id: str
    step: str
    content: dict[str, Any]
    level: str = "INFO"
    occurred_at: str = field(default_factory=lambda: now().strftime("%Y-%m-%d %H:%M:%S"))

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "trace_id": self.trace_id,
            "time": self.occurred_at,
            "level": self.level,
            "step": self.step,
            "content": dict(self.content),
        }

    def to_log_line(self) -> str:
        payload = json.dumps({"step": self.step, **self.content}, ensure_ascii=False, sort_keys=True)
        return f"{self.trace_id}-{self.occurred_at}-{self.level}: {payload}"

    @classmethod
    def from_log_line(cls, line: str) -> "TraceEvent | None":
        match = re.match(
            r"^(?P<trace_id>.+)-(?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})-(?P<level>[A-Z]+): (?P<payload>\{.*\})$",
            line,
        )
        if not match:
            return None
        try:
            payload = json.loads(match.group("payload"))
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        step = payload.pop("step", None)
        if not isinstance(step, str) or not step:
            return None
        return cls(
            trace_id=match.group("trace_id"),
            step=step,
            content=payload,
            level=match.group("level"),
            occurred_at=match.group("time"),
        )


@dataclass(slots=True)
class InMemoryTraceRecorder:
    """将追踪事件保存在内存中，供单元测试和短生命周期运行使用。"""

    events: list[TraceEvent] = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def record(self, trace_id: str, step: str, content: dict[str, Any], *, level: str = "INFO") -> None:
        with self._lock:
            self.events.append(TraceEvent(trace_id=trace_id, step=step, content=content, level=level))

    def get_trace(self, trace_id: str) -> list[TraceEvent]:
        """读取链路日志；返回值只反映当前存储或运行快照。"""
        with self._lock:
            return [item for item in self.events if item.trace_id == trace_id]


_COMPACTABLE_AUX_PROMPT_STEPS = frozenset({
    "customer_visible_content_review_prompt",
    "group_semantic_routing_prompt",
    "wechaty_input_gate_prompt",
    "wechaty_casual_chat_prompt",
})


def _compact_prompt_trace_content(step: str, content: dict[str, Any]) -> dict[str, Any]:
    """落盘高频辅助审查/路由/门控/闲聊 prompt 日志时默认折叠重复的超长静态 system 提示词；
    主 Agent 业务 ``llm_prompt`` 保持完整以兼容调试工作台 ``include_model_io=True`` 查看。
    """
    import hashlib
    import os

    if os.getenv("MAHJONG_TRACE_FULL_SYSTEM_PROMPT", "").strip() == "1":
        return content
    if step not in _COMPACTABLE_AUX_PROMPT_STEPS or not isinstance(content, dict):
        return content
    messages = content.get("messages")
    if not isinstance(messages, list):
        return content
    compacted: list[Any] = []
    changed = False
    for msg in messages:
        if (
            isinstance(msg, dict)
            and msg.get("role") == "system"
            and isinstance(msg.get("content"), str)
            and len(msg["content"]) > 400
        ):
            raw_sys = msg["content"]
            digest = hashlib.sha256(raw_sys.encode("utf-8", errors="ignore")).hexdigest()[:12]
            preview = " ".join(raw_sys[:80].split())
            compacted.append(
                {
                    **msg,
                    "content": f"[system_prompt sha256={digest} chars={len(raw_sys)}] {preview}...",
                }
            )
            changed = True
        else:
            compacted.append(msg)
    if not changed:
        return content
    return {**content, "messages": compacted}


@dataclass(slots=True)
class JsonlTraceRecorder:
    """以 JSONL 追加写入追踪事件，用进程内锁保证并发写完整，并按体积自动轮转防单文件膨胀。"""

    path: str | Path
    max_bytes: int = 50 * 1024 * 1024
    backup_count: int = 3
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        """完成数据类初始化后的依赖组装和不变量校验。"""
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _rotate_if_needed(self) -> None:
        """主日志文件超过阈值时在锁内轮转备份，避免长期运行撑爆磁盘与检索耗时。"""
        if self.max_bytes <= 0 or not self.path.exists():
            return
        try:
            if self.path.stat().st_size < self.max_bytes:
                return
        except OSError:
            return
        backups = max(0, int(self.backup_count))
        if backups == 0:
            try:
                self.path.unlink()
            except OSError:
                pass
            return
        for idx in range(backups, 0, -1):
            src = self.path if idx == 1 else self.path.with_name(f"{self.path.name}.{idx - 1}")
            dst = self.path.with_name(f"{self.path.name}.{idx}")
            if src.exists():
                try:
                    src.replace(dst)
                except OSError:
                    pass

    def record(self, trace_id: str, step: str, content: dict[str, Any], *, level: str = "INFO") -> None:
        compact_content = _compact_prompt_trace_content(step, content)
        event = TraceEvent(trace_id=trace_id, step=step, content=compact_content, level=level)
        with self._lock:
            self._rotate_if_needed()
            with self.path.open("a", encoding="utf-8") as file:
                file.write(event.to_log_line() + "\n")

    def get_trace(self, trace_id: str) -> list[TraceEvent]:
        """读取链路日志；返回值只反映当前存储或运行快照。"""
        if not Path(self.path).exists():
            return []
        events: list[TraceEvent] = []
        prefix = f"{trace_id}-"
        with self._lock:
            for line in Path(self.path).read_text(encoding="utf-8").splitlines():
                if not line.startswith(prefix):
                    continue
                event = TraceEvent.from_log_line(line)
                if event is not None and event.trace_id == trace_id:
                    events.append(event)
        return events


def trace_steps(events: list[TraceEvent]) -> list[str]:
    return [item.step for item in events]


def validate_trace(events: list[TraceEvent]) -> dict[str, Any]:
    """校验链路日志；失败时返回或抛出可审计的原因。"""
    steps = trace_steps(events)
    if "message_deduplicated" in steps:
        required = ["user_input", "message_deduplicated", "final_output"]
        missing = [item for item in required if item not in steps]
        execution_steps = {"context_packed", "context_built", "llm_prompt", "llm_response", "tool_called", "tool_result"}
        if any(item in steps for item in execution_steps):
            missing.append("deduplicated_trace_must_not_execute_llm_or_tools")
        return {"complete": not missing, "missing": missing, "steps": steps}
    budget_denied = any(event.step == "budget_checked" and event.content.get("allowed") is False for event in events)
    llm_failed = "llm_error" in steps
    required = ["user_input", "context_packed", "context_built", "llm_prompt", "budget_checked", "final_output"]
    if not budget_denied and not llm_failed:
        required.append("llm_response")
    if "llm_response" in steps and "action_contract_error" not in steps:
        required.append("action_proposed")
    missing = [item for item in required if item not in steps]
    if "tool_called" in steps:
        for item in [
            "tool_gateway_received",
            "tool_idempotency_checked",
            "tool_definition_checked",
            "tool_schema_checked",
            "tool_gateway_completed",
            "tool_result",
        ]:
            if item not in steps and item not in missing:
                missing.append(item)
        schema_blocked = any(
            event.step == "tool_schema_checked" and event.content.get("allowed") is False
            for event in events
        )
        definition_blocked = any(
            event.step == "tool_definition_checked" and event.content.get("allowed") is False
            for event in events
        )
        permission_blocked = any(
            event.step == "tool_permission_checked" and event.content.get("allowed") is False
            for event in events
        )
        if (
            not schema_blocked
            and not definition_blocked
            and "tool_permission_checked" not in steps
            and "tool_permission_checked" not in missing
        ):
            missing.append("tool_permission_checked")
        if (
            not schema_blocked
            and not definition_blocked
            and not permission_blocked
            and "tool_idempotency_claimed" not in steps
            and "tool_idempotency_claimed" not in missing
        ):
            missing.append("tool_idempotency_claimed")
    expected_state_transitions = 0
    for event in events:
        if event.step != "tool_result":
            continue
        raw_transitions = event.content.get("state_transitions")
        if isinstance(raw_transitions, list):
            expected_state_transitions += len(raw_transitions)
    if expected_state_transitions:
        observed_state_transitions = sum(1 for item in steps if item in {"state_transition", "state_transition_replayed"})
        if observed_state_transitions < expected_state_transitions and "state_transition" not in missing:
            missing.append("state_transition")
    return {"complete": not missing, "missing": missing, "steps": steps}
