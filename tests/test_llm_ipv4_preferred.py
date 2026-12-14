"""验证 LLM 客户端 IPv4 优先建连策略、IPv6 回退及测试 urlopen 替身兼容性。"""

from __future__ import annotations

import socket
import urllib.request

import pytest

from mahjong_agent_runtime.llm import _create_connection_ipv4_first, ipv4_preferred_urlopen


def test_create_connection_ipv4_first_tries_ipv4_before_ipv6(monkeypatch: pytest.MonkeyPatch) -> None:
    """即使 DNS 将 IPv6 排在第一位，建连也必须优先尝试 IPv4，避免死等 IPv6 超时。"""
    attempted: list[tuple[int, tuple]] = []

    class FakeSocket:
        def __init__(self, af: int, socktype: int, proto: int) -> None:
            self.af = af
            self.timeout = None
            self.closed = False

        def settimeout(self, timeout: float | None) -> None:
            self.timeout = timeout

        def connect(self, sa: tuple) -> None:
            attempted.append((self.af, sa))
            if self.af == socket.AF_INET6:
                raise TimeoutError("ipv6 unreachable")

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, family, socktype: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2600:9000::1", port, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("3.173.21.63", port)),
        ],
    )
    monkeypatch.setattr(socket, "socket", FakeSocket)

    sock = _create_connection_ipv4_first(("api.deepseek.com", 443), timeout=5.0)
    assert isinstance(sock, FakeSocket)
    assert attempted == [(socket.AF_INET, ("3.173.21.63", 443))]
    assert sock.timeout == 5.0


def test_create_connection_ipv4_first_falls_back_to_ipv6_when_no_ipv4(monkeypatch: pytest.MonkeyPatch) -> None:
    """纯 IPv6 环境下无 IPv4 记录时，仍能正常回退使用 IPv6 建立连接。"""
    attempted: list[int] = []

    class FakeSocket:
        def __init__(self, af: int, socktype: int, proto: int) -> None:
            self.af = af

        def settimeout(self, timeout: float | None) -> None:
            pass

        def connect(self, sa: tuple) -> None:
            attempted.append(self.af)

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, family, socktype: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2600:9000::1", port, 0, 0)),
        ],
    )
    monkeypatch.setattr(socket, "socket", FakeSocket)

    sock = _create_connection_ipv4_first(("ipv6-only.example", 443), timeout=5.0)
    assert isinstance(sock, FakeSocket)
    assert attempted == [socket.AF_INET6]


def test_ipv4_preferred_urlopen_respects_monkeypatched_urllib(monkeypatch: pytest.MonkeyPatch) -> None:
    """当单测 monkeypatch 了 urllib.request.urlopen 时，自动委派给测试替身而不发真实网络请求。"""
    seen: list[tuple[object, float | None]] = []

    def fake_open(req: object, timeout: float | None = None) -> str:
        seen.append((req, timeout))
        return "stub-response"

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    assert ipv4_preferred_urlopen("fake-req", timeout=3.5) == "stub-response"
    assert seen == [("fake-req", 3.5)]
