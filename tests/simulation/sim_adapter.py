"""Layer 4: bidirectional HTTP adapter and per-user inboxes."""

from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for entry in (SRC, ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from mahjong_agent_runtime import (  # noqa: E402
    AgentRuntime,
    InMemoryTraceRecorder,
    JsonlTraceRecorder,
    OpenAICompatibleAgentClient,
    SQLiteAgentStore,
    ToolGateway,
    TokenBudget,
    UserMessage,
)
from mahjong_agent_runtime.env import load_dotenv_defaults  # noqa: E402
from mahjong_agent_runtime.coordination import FileCoordinationManager  # noqa: E402

try:
    from .behavior_policy import SimulationAction
    from .sim_factory import VirtualUser
    from .sim_state import (
        InboxMessage,
        InMemorySimulationStateBackend,
        ReplyGate,
        SimulationStateBackend,
    )
except ImportError:  # pragma: no cover - 直接执行脚本时使用本地导入
    from behavior_policy import SimulationAction  # type: ignore
    from sim_factory import VirtualUser  # type: ignore
    from sim_state import (  # type: ignore
        InboxMessage,
        InMemorySimulationStateBackend,
        ReplyGate,
        SimulationStateBackend,
    )


SQLITE_LOCK_MARKERS = (
    "database is locked",
    "database table is locked",
    "database schema is locked",
)
MENTION_PATTERN = re.compile(r"@([\u4e00-\u9fa5a-zA-Z0-9]+)")


@dataclass(slots=True)
class RequestOutcome:
    action: SimulationAction
    sent: bool
    latency_ms: float = 0.0
    status_code: int = 0
    response: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    sent_at: float | None = None
    inbox_deliveries: int = 0
    next_speaker_only: str | None = None

    @property
    def sqlite_lock_error(self) -> bool:
        searchable = f"{self.error} {json.dumps(self.response, ensure_ascii=False)}".lower()
        return any(marker in searchable for marker in SQLITE_LOCK_MARKERS)


class StaticAgentLLMClient:
    """固定种子离线桩：显式语义分类合同与一次只读工具调用，不衡量语言理解效果。"""

    def __init__(self, *, seed: int = 42) -> None:
        self._lock = threading.Lock()
        self.call_count = 0
        self.semantic_call_count = 0
        self.semantic_intent = "query"
        self._random = random.Random(seed)

    def complete(self, messages: list[dict[str, str]], *, trace_id: str, timeout_seconds: float) -> str:
        del trace_id, timeout_seconds
        with self._lock:
            self.call_count += 1
        payload = self._context_payload(messages)
        if "topic_action" in (payload.get("output_contract") or {}).get("required", []):
            return json.dumps(self._semantic_topic_result(payload), ensure_ascii=False)
        previous_tool_results = payload.get("previous_tool_results") or []
        action = self._terminal_action(payload) if previous_tool_results else self._tool_action()
        return json.dumps(action, ensure_ascii=False)

    def _semantic_topic_result(self, payload: dict[str, Any]) -> dict[str, Any]:
        """离线桩显式固定语义结果，只验证装配与合同；不声称能理解自然语言。"""
        with self._lock:
            self.semantic_call_count += 1
        # 专项测试可显式选择旁观；生产模型不会读取这个测试开关。
        irrelevant = self.semantic_intent == "chitchat"
        passive = self.semantic_intent in {"chitchat", "member_discussion", "self_recruitment"}
        tasks = payload.get("own_context", {}).get("tasks", [])
        task = tasks[0] if len(tasks) == 1 and not passive else None
        quoted = [item for item in payload.get("candidates", []) if item.get("quoted_reference")]
        candidate = quoted[0] if len(quoted) == 1 and not irrelevant else None
        topic_id = task["topic_id"] if task else candidate["topic_id"] if candidate else None
        return {
            "intent": self.semantic_intent,
            "topic_action": "none" if irrelevant else "existing" if topic_id else "new",
            "topic_id": topic_id,
            "goal_relation": "none" if passive else "continue" if task else "new",
            "task_context_id": task["task_context_id"] if task else None,
            "public_summary": {}, "constraints": {},
            "source_message_id": payload["message"]["message_id"],
            "confidence": 0.5,
            "reasoning": "离线固定分类桩，仅检验入口合同与持久化，不用于衡量语义能力。",
        }

    @staticmethod
    def _context_payload(messages: list[dict[str, str]]) -> dict[str, Any]:
        for message in reversed(messages):
            if message.get("role") != "user":
                continue
            try:
                payload = json.loads(message.get("content") or "{}")
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
        return {}

    @staticmethod
    def _tool_action() -> dict[str, Any]:
        return {
            "goal": "查询当前可用麻将局",
            "objective_status": "needs_tool",
            "reasoning_summary": "模拟压测固定先读取当前局池。",
            "objective_state": {
                "current_phase": "query_existing_games",
                "known_facts": {},
                "missing_facts": [],
                "blockers": [],
            },
            "objective_plan": [
                {
                    "step_id": "search_pool",
                    "title": "查询当前局池",
                    "status": "in_progress",
                    "tool": "search_current_games",
                    "depends_on": [],
                    "decision_rule": "读取工具结果后结束本轮模拟。",
                }
            ],
            "plan_revision_reason": "模拟客户端使用固定只读工具调用覆盖后端链路。",
            "reply_to_user": "",
            "tool_calls": [
                {
                    "call_id": "search_pool",
                    "depends_on": [],
                    "name": "search_current_games",
                    "arguments": {"requirement": {}, "limit": 5},
                    "reason": "压测 Tool Gateway 和 SQLite 读取链路。",
                }
            ],
            "needs_human": False,
            "stop_reason": {
                "can_stop": False,
                "why": "必须等待局池查询结果。",
                "pending_work": ["查询当前局池"],
                "depends_on_tool_results": True,
            },
            "badcase": None,
        }

    def _terminal_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        current_message = payload.get("current_message") or {}
        sender_name = str(current_message.get("sender_name") or "").strip()
        prefix = f"@{sender_name} " if sender_name else ""
        reply = prefix + self._random.choice(
            (
                "你几点方便？",
                "大概几点能到？",
                "你这边几人？",
                "打多大的？",
                "烟有要求吗？",
            )
        )
        return {
            "goal": "查询当前可用麻将局",
            "objective_status": "completed",
            "reasoning_summary": "局池查询已完成，本轮模拟结束。",
            "objective_state": {
                "current_phase": "answer_user",
                "known_facts": {"pool_checked": True},
                "missing_facts": [],
                "blockers": [],
            },
            "objective_plan": [
                {
                    "step_id": "search_pool",
                    "title": "查询当前局池",
                    "status": "done",
                    "tool": "search_current_games",
                    "depends_on": [],
                    "decision_rule": "工具查询完成。",
                }
            ],
            "plan_revision_reason": "收到只读工具结果后生成固定模拟回复。",
            "reply_to_user": reply,
            "tool_calls": [],
            "needs_human": False,
            "stop_reason": {
                "can_stop": True,
                "why": "工具结果已经返回并生成回复。",
                "pending_work": [],
                "depends_on_tool_results": True,
            },
            "badcase": None,
        }


def required_llm_mode(environ: dict[str, str] | None = None) -> str:
    """Make model cost selection explicit; there is intentionally no default."""

    environment = os.environ if environ is None else environ
    mode = str(environment.get("SIM_LLM_MODE") or "").strip().lower()
    if mode not in {"mock", "real"}:
        raise RuntimeError("SIM_LLM_MODE is required and must be exactly 'mock' or 'real'.")
    return mode


def build_runtime(
    store: SQLiteAgentStore,
    mode: str,
    *,
    seed: int = 42,
    offline_client: Any = None,
    model_client: Any = None,
    reply_review_client: Any = None,
    trace_recorder: Any = None,
    local_coordination: bool = False,
    tool_gateway: ToolGateway | None = None,
) -> tuple[AgentRuntime, Any]:
    """显式选择真实供应商或离线合同桩，真实模式同时启用回复审查。

    离线桩仅实现主 Agent 和语义路由合同，不能用其通过率代替真实模型验收。
    """

    if mode not in {"mock", "real"}:
        raise RuntimeError("mode must be exactly 'mock' or 'real'")
    if (offline_client is not None and mode != "mock") or (model_client is not None and mode != "real"):
        raise ValueError("客户端必须与所选的离线或真实模式一致")
    coordination = FileCoordinationManager(store.path.parent / ".agent-runtime-locks") if local_coordination else None
    if mode == "real":
        from scripts.agent_runtime_app import (
            assemble_live_runtime, build_context_summary_client, build_customer_visible_text_generation_client,
            build_reply_self_review_client, env_bool,
        )

        load_dotenv_defaults(ROOT / ".env")
        llm_client = model_client if model_client is not None else OpenAICompatibleAgentClient.from_env()
        if llm_client is None:
            raise RuntimeError(
                "SIM_LLM_MODE=real requires MAHJONG_LLM_API_KEY and MAHJONG_LLM_MODEL."
            )
        config = getattr(llm_client, "config", None)
        # 真模型回放保留本地执行证据，面板单独投影可展示的字段。
        trace = trace_recorder if trace_recorder is not None else JsonlTraceRecorder(store.path.parent / "agent_trace.log")
        review_client = reply_review_client if reply_review_client is not None else build_reply_self_review_client(config)
        # 由生产运行时装配读取门禁共用的时限配置，避免同一配置在评测入口被截断。
        runtime = assemble_live_runtime(
            store, trace, llm_client, tool_gateway=tool_gateway, coordination_manager=coordination,
            text_generation_client=build_customer_visible_text_generation_client(config),
            reply_review_client=review_client,
            summary_client=build_context_summary_client(config) if env_bool("MAHJONG_CONTEXT_SUMMARY_ENABLED", True) else None,
        )
        return runtime, llm_client
    llm_client = offline_client if offline_client is not None else StaticAgentLLMClient(seed=seed)
    runtime = AgentRuntime(
        llm_client=llm_client,
        store=store,
        tool_gateway=tool_gateway if tool_gateway is not None else ToolGateway(store),
        llm_timeout_seconds=45.0,
        trace_recorder=trace_recorder if trace_recorder is not None else InMemoryTraceRecorder(),
        token_budget=TokenBudget(max_tokens_per_call=int(os.getenv("MAHJONG_AGENT_MAX_TOKENS_PER_CALL", "64000")),
                                 max_calls_per_turn=int(os.getenv("MAHJONG_AGENT_MAX_CALLS_PER_TURN", "8"))),
        customer_visible_text_generation_enabled=False,
        reply_self_review_enabled=False,
        context_summary_manager=None,
        coordination_manager=coordination,
    )
    return runtime, llm_client


class SimulationHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], runtime: AgentRuntime) -> None:
        super().__init__(address, SimulationRequestHandler)
        self.runtime = runtime
        self.group_receipts = {}
        self.group_request_locks = {}
        self.group_receipt_lock = threading.Lock()


class SimulationRequestHandler(BaseHTTPRequestHandler):
    """Isolated HTTP ingress; the pressure client never calls Runtime directly."""

    server: SimulationHTTPServer

    def do_POST(self) -> None:  # noqa: N802 - 方法名由 BaseHTTPRequestHandler 接口约定
        if self.path != "/api/message":
            self._json({"error": "not_found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            required = ("conversation_id", "sender_id", "sender_name", "message_id")
            if (payload.get("metadata") or {}).get("event_type") != "message_recalled":
                required += ("text",)
            missing = [key for key in required if not str(payload.get(key) or "").strip()]
            if missing:
                self._json({"error": "missing_required_fields", "missing_fields": missing}, status=400)
                return
            metadata = dict(payload.get("metadata") or {})
            source_conversation_id = str(payload["conversation_id"])
            conversation_id = source_conversation_id
            raw = metadata.get("raw_wechat_payload") or {}
            if raw.get("is_room") is True:
                try:
                    from .group_transport import process_group_payload
                except ImportError:
                    from group_transport import process_group_payload
                room_id = str((raw.get("room") or {}).get("id") or metadata.get("group_id") or "")
                key = (room_id, str(payload['sender_id']), str(payload['message_id']))
                # 仅同一消息串行；不同客户仍可并行，避免模拟器把并发问题藏在全局锁后。
                with self.server.group_receipt_lock:
                    lock = self.server.group_request_locks.setdefault(key, threading.Lock())
                with lock:
                    cached = self.server.group_receipts.get(key)
                    if cached is not None:
                        if cached['input'] != payload:
                            raise ValueError('simulation message id conflict')
                        response = {**cached['response'], 'delivery_deduplicated': True}
                    else:
                        with self.server.group_receipt_lock:
                            prior_receipts = {k: v['response'] for k, v in self.server.group_receipts.items()}
                        response = process_group_payload(self.server.runtime, payload, prior_receipts)
                        response['simulation_observation'] = simulation_execution_observation(self.server.runtime, response['trace_id'])
                        with self.server.group_receipt_lock:
                            self.server.group_receipts[key] = {'input': payload, 'response': response}
                self._json(response)
                return
            message = UserMessage(
                conversation_id=conversation_id,
                sender_id=str(payload["sender_id"]),
                sender_name=str(payload["sender_name"]),
                message_id=str(payload["message_id"]),
                text=str(payload["text"]),
                metadata=metadata,
            )
            result = self.server.runtime.handle_user_message(
                message,
                trace_id=str(payload.get("trace_id") or "") or None,
            )
            response = result.to_dict()
            response["operational_state"] = {"follow_ups": [task.to_dict() for task in self.server.runtime.store.scheduled_tasks.values()
                                                          if task.task_type == "conversation_follow_up" and task.conversation_id == message.conversation_id
                                                          and task.subject_id == message.sender_id]}
            response["simulation_observation"] = simulation_execution_observation(self.server.runtime, result.trace_id)
            if result.final_reply and not self.server.runtime.store.claim_assistant_reply_delivery(message.conversation_id, trace_id=result.trace_id):
                response.update(final_reply="", status="superseded")
            self._json(response)
            if response.get("final_reply"):
                self.server.runtime.store.mark_assistant_reply_delivered(message.conversation_id, trace_id=result.trace_id)
        except json.JSONDecodeError:
            self._json({"error": "invalid_json"}, status=400)
        except Exception as exc:  # 将后端错误写入模拟报告，便于定位失败链路。
            self._json({"error": type(exc).__name__, "detail": str(exc)}, status=500)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        del format, args

    def _json(self, payload: dict[str, Any], *, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def simulation_execution_observation(runtime: AgentRuntime, trace_id: str) -> dict[str, Any]:
    """从本轮实际 trace 提取画像和停止原因，供审阅，不反向作为模型输入。

    不导出模型请求全文、原始供应商异常或密钥，仅保留可判定画像是否可用的投影、
    合同错误分类和预算/执行停止原因。
    """

    events = runtime.trace_recorder.get_trace(trace_id)
    contexts = [event.content for event in events if event.step == "context_built"]
    failures = []
    for event in events:
        if event.step == "action_contract_error":
            failures.append({"step": event.step, "errors": event.content.get("errors") or []})
        elif event.step == "llm_error":
            failures.append({"step": event.step, "error_type": event.content.get("error_type")})
        elif event.step == "budget_checked" and not event.content.get("allowed"):
            failures.append({"step": event.step, "reason": event.content.get("reason")})
    final = next((event.content for event in reversed(events) if event.step == "final_output"), {})
    return {"profile_context_recorded": bool(contexts),
            "model_call_observed": any(event.step in {"llm_response", "llm_error"} for event in events),
            "sender_profile": contexts[0].get("sender_profile") if contexts else None,
            "execution_failures": failures, "stop_reason": final.get("reason"),
            "runtime_status": final.get("status")}


@contextmanager
def running_http_backend(runtime: AgentRuntime) -> Iterator[str]:
    server = SimulationHTTPServer(("127.0.0.1", 0), runtime)
    thread = threading.Thread(target=server.serve_forever, name="simulation-http", daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


class SimulationAdapter:
    """Send WeChat-shaped HTTP payloads and fan replies into virtual inboxes."""

    def __init__(
        self,
        *,
        base_url: str,
        users: list[VirtualUser],
        request_timeout_seconds: float = 30.0,
        state_backend: SimulationStateBackend | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.request_timeout_seconds = max(0.1, float(request_timeout_seconds))
        self._user_ids = [user.customer_id for user in users]
        self._user_ids_by_name: dict[str, list[str]] = {}
        for user in users:
            self._user_ids_by_name.setdefault(user.display_name, []).append(user.customer_id)
        self.state_backend = state_backend or InMemorySimulationStateBackend(self._user_ids)

    def inbox_for(self, customer_id: str) -> list[InboxMessage]:
        return self.state_backend.inbox_for(customer_id)

    def inbox_sizes(self) -> dict[str, int]:
        return self.state_backend.inbox_sizes()

    def next_speaker_only(
        self,
        conversation_id: str,
        thread_id: str | None = None,
    ) -> str | None:
        """Return the user holding the next turn in one logical topic."""

        gate = self.state_backend.reply_gate(conversation_id, thread_id)
        return gate.expected_user_id if gate is not None else None

    def expired_speaker_locks(
        self,
        timeout_seconds: float,
        *,
        now: float | None = None,
    ) -> list[ReplyGate]:
        """Snapshot topic gates old enough for the timeout safety valve."""

        return self.state_backend.expired_reply_gates(timeout_seconds, now=now)

    def seconds_until_lock_timeout(
        self,
        timeout_seconds: float,
        *,
        now: float | None = None,
    ) -> float | None:
        return self.state_backend.seconds_until_reply_gate_timeout(
            timeout_seconds,
            now=now,
        )

    def release_speaker_lock(
        self,
        conversation_id: str,
        thread_id: str | None = None,
        *,
        expected_user_id: str | None = None,
    ) -> bool:
        """Release one topic gate, optionally checking its current owner."""

        return self.state_backend.release_reply_gate(
            conversation_id,
            thread_id,
            expected_user_id=expected_user_id,
        )

    def send(self, action: SimulationAction, *, deadline: float) -> RequestOutcome:
        payload = action.to_wechat_payload()
        self.state_backend.publish_event(
            "user_message",
            {
                "conversation_id": action.conversation_id,
                "thread_id": action.thread_id,
                "source_message_id": action.message_id,
                "sender_id": action.sender_id,
                "sender_name": action.sender_name,
                "channel": action.channel,
                "text": action.text,
                "dialog_phase": action.dialog_phase,
            },
        )
        request = urllib.request.Request(
            f"{self.base_url}/api/message",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        started = time.perf_counter()
        sent_at = time.monotonic()
        timeout = min(self.request_timeout_seconds, max(0.1, deadline - time.monotonic()))
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
                parsed = json.loads(body) if body else {}
                result = RequestOutcome(
                    action=action,
                    sent=True,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    status_code=int(response.status),
                    response=parsed if isinstance(parsed, dict) else {"raw": parsed},
                    sent_at=sent_at,
                )
                result.inbox_deliveries = self._deliver_reply(result)
                return result
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body) if body else {}
            except json.JSONDecodeError:
                parsed = {"raw": body}
            return RequestOutcome(
                action=action,
                sent=True,
                latency_ms=(time.perf_counter() - started) * 1000,
                status_code=int(exc.code),
                response=parsed if isinstance(parsed, dict) else {"raw": parsed},
                error=f"HTTP {exc.code}",
                sent_at=sent_at,
            )
        except Exception as exc:
            return RequestOutcome(
                action=action,
                sent=True,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}",
                sent_at=sent_at,
            )

    def _deliver_reply(self, outcome: RequestOutcome) -> int:
        """只按后端实际发送收据投递，群入站不会自动获得群广播权限。"""
        if outcome.response.get('delivery_deduplicated'):
            return 0
        trace_id = str(outcome.response.get("trace_id") or "")
        processing = outcome.response.get('group_processing')
        if outcome.action.channel == 'group':
            if not isinstance(processing, dict) or processing.get('entrypoint') != 'GroupMessageHandler':
                return 0
            outputs = processing.get('outputs') or []
        else:
            reply = str(outcome.response.get('final_reply') or '')
            outputs = [{'channel':'private', 'recipient_id':outcome.action.sender_id, 'text':reply,
                        'conversation_id':outcome.action.conversation_id}] if reply else []
        deliveries = 0
        for output in outputs:
            reply = str(output.get('text') or '')
            channel = output.get('channel')
            if not reply or channel not in {'group', 'private'}:
                continue
            recipients = self._user_ids if channel == 'group' else [output.get('recipient_id')]
            if any(recipient not in self._user_ids for recipient in recipients):
                raise ValueError('simulation recipient is outside the configured population')
            conversation_id = str(output.get('conversation_id') or outcome.action.conversation_id)
            if channel == 'group':
                outcome.next_speaker_only = self._update_next_speaker(conversation_id,
                    outcome.action.thread_id, reply, source_message_id=outcome.action.message_id)
            self.state_backend.append_inboxes([
                InboxMessage(recipient_id=recipient, sender='mahjong_agent', text=reply, trace_id=trace_id,
                    source_message_id=outcome.action.message_id, channel=channel, received_at=time.time(),
                    conversation_id=conversation_id, thread_id=outcome.action.thread_id)
                for recipient in recipients])
            self.state_backend.publish_event('agent_message', {
                'conversation_id':conversation_id, 'thread_id':outcome.action.thread_id,
                'source_message_id':outcome.action.message_id, 'trace_id':trace_id, 'channel':channel,
                'text':reply, 'recipient_ids':recipients, 'next_speaker_only':outcome.next_speaker_only})
            deliveries += len(recipients)
        return deliveries

    def _update_next_speaker(
        self,
        conversation_id: str,
        thread_id: str,
        reply: str,
        *,
        source_message_id: str,
    ) -> str | None:
        """Translate an Agent ``@nickname`` into a topic-scoped reply gate."""

        mentioned_user_id: str | None = None
        for nickname in MENTION_PATTERN.findall(reply):
            matches = self._user_ids_by_name.get(nickname, [])
            if len(matches) == 1:
                mentioned_user_id = matches[0]
                break

        if mentioned_user_id is None:
        # 一次广播只释放当前话题；群内其他话题保留各自的门控，
        # 可以继续独立推进。
            self.state_backend.release_reply_gate(conversation_id, thread_id)
            return None
        self.state_backend.set_reply_gate(
            ReplyGate(
                conversation_id=conversation_id,
                thread_id=thread_id,
                expected_user_id=mentioned_user_id,
                source_message_id=source_message_id,
                acquired_at=time.time(),
            )
        )
        return mentioned_user_id
