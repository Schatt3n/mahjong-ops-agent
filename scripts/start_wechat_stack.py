#!/usr/bin/env python3
"""串联本机 agent-wechat、主 Agent 和通道适配器的启动及回收。"""

from __future__ import annotations

import argparse
import fcntl
import getpass
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
from threading import Thread
import time
from urllib.parse import urlsplit
import warnings

if __package__:
    from .check_agent_wechat_update import check_for_update
    from .wechat_model_setup import ModelSetupCancelled, configure_model_in_browser
    from .wechat_stack_stop import LOCK_PATH, StopControl, stop_running_stack
else:
    from check_agent_wechat_update import check_for_update
    from wechat_model_setup import ModelSetupCancelled, configure_model_in_browser
    from wechat_stack_stop import LOCK_PATH, StopControl, stop_running_stack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mahjong_agent_runtime.env import load_dotenv_defaults, read_dotenv_values  # noqa: E402
from mahjong_agent_runtime.llm import AgentLLMConfig, OpenAICompatibleAgentClient, default_base_url  # noqa: E402

HOST = "127.0.0.1"
ADAPTER = "integrations/agent-wechat-adapter/src/main.mjs"
MODEL_ENV_NAME = ".env.wechat-model.local"
MODEL_PROVIDER = "MAHJONG_LLM_PROVIDER"
MODEL_NAME = "MAHJONG_LLM_MODEL"
MODEL_ENDPOINT = "MAHJONG_LLM_BASE_URL"
MODEL_FORMAT = "MAHJONG_LLM_RESPONSE_FORMAT"
MODEL_PROTOCOL = "MAHJONG_LLM_API_PROTOCOL"
MODEL_KEY = "MAHJONG_LLM_API_KEY"
MODEL_PUBLIC_FIELDS = (MODEL_PROVIDER, MODEL_NAME, MODEL_ENDPOINT, MODEL_FORMAT, MODEL_PROTOCOL)


class LaunchError(Exception):
    """启动前置条件或组件就绪检查失败，错误消息可直接展示。"""


def model_is_configured() -> bool:
    """复用 Runtime 的配置工厂检查主模型与备用模型设置，不发起模型请求。"""
    try:
        return OpenAICompatibleAgentClient.from_env() is not None
    except ValueError:
        raise LaunchError(f"主 Agent 模型配置无效，请检查 .env 和 {MODEL_ENV_NAME}。") from None


def model_route(values: dict[str, str]) -> tuple[str, str]:
    """解析供应商和认证目标，把预设与手填的同一地址视为同一路由。"""
    provider = values.get(MODEL_PROVIDER, "").strip().lower() or "deepseek"
    endpoint = values.get(MODEL_ENDPOINT, "").strip().rstrip("/")
    return provider, endpoint or default_base_url(provider)


def validate_model_settings(values: dict[str, str]) -> None:
    """在本地校验设置页输入，确认凭证目标和实际 Runtime 请求合同。"""
    if any(not char.isprintable() or char in "\"'" for value in values.values() for char in value):
        raise ValueError("配置包含不支持的引号或控制字符。")
    key = values.get(MODEL_KEY, "")
    model = values.get(MODEL_NAME, "")
    if not key or not key.isascii() or any(char.isspace() for char in key) or not model:
        raise ValueError("请填写模型名称和有效的 API key。")
    provider, endpoint = model_route(values)
    if provider == "openai_compatible" and not values.get(MODEL_ENDPOINT):
        raise ValueError("自定义接口需要填写服务的 Base URL。")
    try:
        url = urlsplit(endpoint)
        loopback_http = url.scheme == "http" and url.hostname in {HOST, "localhost", "::1"}
        if (
            (url.scheme != "https" and not loopback_http) or not url.hostname
            or url.username is not None or url.password is not None or url.query or url.fragment
            or url.path.endswith(("/chat/completions", "/responses")) or any(char.isspace() for char in endpoint)
        ):
            raise ValueError
        _ = url.port
    except ValueError:
        raise ValueError("请填写 HTTPS Base URL 或本机 HTTP 地址，末尾省略 /chat/completions 或 /responses。") from None
    response_format = values.get(MODEL_FORMAT, "json_object")
    if response_format not in {"json_object", "text", ""}:
        raise ValueError("请选择 JSON 对象、文本或由供应商决定的响应格式。")
    protocol = values.get(MODEL_PROTOCOL, "chat_completions")
    if protocol not in {"chat_completions", "responses"}:
        raise ValueError("请选择 Chat Completions 或 Responses 接口。")
    try:
        AgentLLMConfig(
            api_key=key, provider=provider, model=model, base_url=endpoint,
            response_format=response_format, api_protocol=protocol,
        )
    except ValueError:
        raise ValueError("该供应商需要使用它的正式接口地址。") from None


def load_saved_model(path: Path, hints: dict[str, str]) -> dict[str, str]:
    """只复用完整保存的凭证，允许同一路由的外部设置覆盖模型或响应格式。"""
    allowed = (*MODEL_PUBLIC_FIELDS, MODEL_KEY)
    saved = {name: value for name, value in read_dotenv_values(path).items() if name in allowed}
    if not saved.get(MODEL_KEY):
        return {}
    try:
        validate_model_settings(saved)
        candidate = {**saved, **hints}
        if model_route(candidate) == model_route(saved):
            validate_model_settings(candidate)
            return candidate
    except ValueError:
        return {}
    # 部分配置不足以换供应商；整组使用保存的配置，避免向不同地址发送旧 key。
    return saved


def prompt_model_in_terminal(initial: dict[str, str]) -> dict[str, str]:
    """桌面不可用时，允许在终端为已知模型安全补齐 key。"""
    if not initial.get(MODEL_NAME):
        raise LaunchError("请在 .env 中配置模型名称、供应商和 API key。")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("请输入模型 API key（输入不会显示） ").strip()
    except (EOFError, getpass.GetPassWarning):
        raise LaunchError("请在终端启动并输入模型 API key，或先在 .env 中配置模型。") from None
    return {**initial, MODEL_KEY: key}


def require_runtime_model(path: Path) -> None:
    """复用既有配置，首次设置经校验后以私有文件原子保存。"""
    if model_is_configured():
        return
    hints = {
        name: os.environ[name].strip() for name in MODEL_PUBLIC_FIELDS
        if name in os.environ and (os.environ[name].strip() or name == MODEL_FORMAT)
    }
    saved = load_saved_model(path, hints)
    if saved:
        # 完整发布同一组路由，清掉不适用的部分地址和响应格式。
        os.environ.update({
            MODEL_PROVIDER: "deepseek", MODEL_ENDPOINT: "", MODEL_FORMAT: "json_object",
            MODEL_PROTOCOL: "chat_completions", **saved,
        })
        if model_is_configured():
            return

    provider = hints.get(MODEL_PROVIDER) or ("openai_compatible" if MODEL_ENDPOINT in hints else "deepseek")
    initial = {MODEL_PROVIDER: provider, MODEL_FORMAT: "json_object", **hints}
    if provider == "deepseek":
        initial.setdefault(MODEL_NAME, "deepseek-flash")
    try:
        settings = configure_model_in_browser(initial=initial, validate=validate_model_settings)
    except ModelSetupCancelled as error:
        raise LaunchError(str(error)) from None
    if settings is None:
        settings = prompt_model_in_terminal(initial)
    try:
        validate_model_settings(settings)
    except ValueError as error:
        raise LaunchError(str(error)) from None

    os.environ.update({MODEL_ENDPOINT: "", MODEL_FORMAT: "json_object", MODEL_PROTOCOL: "chat_completions", **settings})
    if not model_is_configured():
        raise LaunchError("缺少主 Agent 模型配置，请检查 .env。")
    # 保存操作只替换启动器维护的配置文件，项目 .env 仍由使用者管理。
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f"{path.name}.", encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.writelines(f"{name}={value}\n" for name, value in settings.items())
            file.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"已保存本机模型配置到 {MODEL_ENV_NAME}。", flush=True)


def bootstrap_tool(name: str, stack: Stack) -> str:
    """依赖安装归启动器管理，取消时一并回收下载进程。"""
    label = f"{name} 安装"
    try:
        child = stack.spawn(label, ["bash", str(ROOT / "scripts/bootstrap_wechat_tool.sh"), name], stdout=subprocess.PIPE)
        output, _ = child.communicate()
        stack.children.pop(label)
        path = output.decode("utf-8").strip()
        if child.returncode == 0 and path and os.access(path, os.X_OK):
            return path
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    raise LaunchError(f"{name} 安装失败，请查看上方的依赖安装信息。")


def resolve_node(stack: Stack) -> str:
    """优先使用已有的 Node.js 20+，缺失时由项目安装；显式指定的路径需要有效。"""
    configured = os.getenv("MAHJONG_WECHAT_NODE_BIN")
    candidate = os.path.expanduser(configured) if configured else shutil.which("node")
    if candidate:
        try:
            version = subprocess.check_output([candidate, "--version"], text=True, timeout=5).strip()
            if int(version.lstrip("v").split(".")[0]) >= 20:
                return candidate
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    if configured:
        raise LaunchError("MAHJONG_WECHAT_NODE_BIN 必须指向可用的 Node.js 20 或更高版本。")
    return bootstrap_tool("node", stack)


def local_path(key: str, default: Path) -> Path:
    """把本机配置里的相对路径和用户目录路径统一交给子进程。"""
    return Path(os.getenv(key) or default).expanduser().resolve()


def initialized_wechat_data_dir(path: Path) -> bool:
    """只承认当前用户拥有的私有注册库和令牌文件，不读取其中的内容。"""
    try:
        for name in ("registry.sqlite", "api-token"):
            entry = (path / name).lstat()
            if not stat.S_ISREG(entry.st_mode) or entry.st_uid != os.getuid() or entry.st_mode & 0o077:
                return False
    except OSError:
        return False
    return True


def previous_worktree_data_dirs(wx_port: int) -> set[Path]:
    """从同仓库工作树的本机配置查找同一服务地址，禁止猜测诊断或备份目录。"""
    try:
        output = subprocess.check_output(
            ["git", "worktree", "list", "--porcelain", "-z"], cwd=ROOT, stderr=subprocess.DEVNULL, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        # 源码压缩包或旧 Git 也可以使用标准目录和显式配置。
        return set()
    url = f"http://{HOST}:{wx_port}"
    default_url = f"http://{HOST}:6174"
    candidates: set[Path] = set()
    for field in output.split(b"\0"):
        if not field.startswith(b"worktree "):
            continue
        try:
            checkout = Path(os.fsdecode(field.removeprefix(b"worktree "))).resolve()
            if checkout == ROOT:
                continue
            config = read_dotenv_values(checkout / ".env") | read_dotenv_values(checkout / ".env.wechat-stack.local")
            value = config.get("MAHJONG_WECHAT_DATA_DIR")
            if not value or (config.get("MAHJONG_AGENT_WECHAT_BASE_URL") or default_url).removesuffix("/") != url:
                continue
            candidate = (checkout / Path(value).expanduser()).resolve()
            if initialized_wechat_data_dir(candidate):
                candidates.add(candidate)
        except (OSError, RuntimeError, ValueError):
            # 已移除的工作树和不可读的本机配置都不能作为自动复用来源。
            continue
    return candidates


def resolve_wechat_data_dir(wx_port: int) -> Path:
    """优先保留本次部署的配置，换工作树时复用唯一已初始化的旧目录。"""
    xdg_data = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share")
    default = local_path("MAHJONG_WECHAT_DATA_DIR", xdg_data / "agent-wechat")
    if os.getenv("MAHJONG_WECHAT_DATA_DIR") or initialized_wechat_data_dir(default):
        return default
    candidates = previous_worktree_data_dirs(wx_port)
    if len(candidates) > 1:
        raise LaunchError("发现多个旧微信数据目录，请设置 MAHJONG_WECHAT_DATA_DIR 选择一个目录。")
    if candidates:
        print("找到同仓库已配置的微信数据目录，将优先尝试恢复登录。", flush=True)
        return candidates.pop()
    return default


def read_token(path: Path) -> str:
    """读取本机令牌，允许负责生成它的服务尚未启动。"""
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def get_json(port: int, route: str, token: str = "") -> tuple[int, dict]:
    """直连回环接口，令牌不会经过代理或被重定向。"""
    conn = http.client.HTTPConnection(HOST, port, timeout=2)
    try:
        conn.request("GET", route, headers={"Authorization": f"Bearer {token}"} if token else {})
        with conn.getresponse() as response:
            status = response.status
            data = json.loads(response.read()) if status == 200 else {}
        return status, data if isinstance(data, dict) else {}
    except (OSError, ValueError, http.client.HTTPException):
        return 0, {}
    finally:
        conn.close()


def post_json(port: int, route: str, body: dict, token: str = "") -> tuple[int, dict]:
    """向本机回环控制面发送 JSON POST 请求，用于热重启后恢复外发开关。"""
    conn = http.client.HTTPConnection(HOST, port, timeout=2)
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json", "Content-Length": str(len(payload))}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        conn.request("POST", route, body=payload, headers=headers)
        with conn.getresponse() as response:
            status = response.status
            raw = response.read()
            data = json.loads(raw) if raw and status == 200 else {}
        return status, data if isinstance(data, dict) else {}
    except (OSError, ValueError, http.client.HTTPException):
        return 0, {}
    finally:
        conn.close()


def snapshot_adapter_switches(adapter_port: int) -> dict[str, bool]:
    """热重启前读取当前在线适配器的外发开关快照，未在线或未开启时均为 False。"""
    status, health = get_json(adapter_port, "/health")
    if status != 200 or health.get("adapter") != "agent-wechat":
        return {"send_channel_enabled": False, "auto_send_reply": False}
    return {
        "send_channel_enabled": health.get("send_channel_enabled") is True,
        "auto_send_reply": health.get("auto_send_reply") is True,
    }


def restore_adapter_switches(adapter_port: int, switches: dict[str, bool], token: str = "") -> dict[str, bool]:
    """仅在热重启且原状态已显式开启时恢复适配器外发开关，冷启动绝不自动打开。"""
    restored = {"send_channel_enabled": False, "auto_send_reply": False}
    if switches.get("send_channel_enabled") is True:
        status, data = post_json(adapter_port, "/send-channel", {"enabled": True}, token=token)
        restored["send_channel_enabled"] = status == 200 and data.get("send_channel_enabled") is True
    if switches.get("auto_send_reply") is True:
        status, data = post_json(adapter_port, "/auto-send", {"enabled": True}, token=token)
        restored["auto_send_reply"] = status == 200 and data.get("auto_send_reply") is True
    return restored


def existing_listener(port: int, route: str, expected: tuple[str, str]) -> dict:
    """只接入符合项目健康接口的服务，端口冲突时保留原进程。"""
    try:
        with socket.create_connection((HOST, port), timeout=1):
            pass
    except ConnectionRefusedError:
        return {}
    _, health = get_json(port, route)
    field, value = expected
    if health.get(field) != value:
        raise LaunchError(f"端口 {port} 已占用，健康检查与预期服务不符。")
    return health


def select_account(accounts: list[dict], configured: str) -> dict | None:
    """空注册表可创建账号，多账号时只接受唯一匹配的 ID 或别名。"""
    if not accounts and not configured:
        return None
    if not configured and len(accounts) == 1:
        return accounts[0]
    matches = [item for item in accounts if configured and configured in (item.get("id"), item.get("alias"))]
    if len(matches) != 1:
        raise LaunchError("请将 MAHJONG_AGENT_WECHAT_ACCOUNT 设为唯一的 agent-wechat 账号 ID 或别名。")
    return matches[0]


def is_online(account: dict) -> bool:
    """连接已经在线且会话已通过认证后，适配器才可以固定账号和游标。"""
    return account.get("authenticated") is True and account.get("connection") == "online"


def show_qr(image: Path) -> subprocess.Popen | None:
    """在 macOS 启动独立扫码窗口，无法打开时将临时图片路径交给用户。"""
    try:
        if sys.platform == "darwin":
            return subprocess.Popen(
                ["osascript", "-l", "JavaScript", str(ROOT / "scripts/wechat_login_qr.js"), str(image)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        subprocess.run(
            ["xdg-open", str(image)], check=True, timeout=5,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        print(f"请手动打开 {image}", flush=True)
    return None


def close_qr(window: subprocess.Popen | None) -> None:
    """只回收本次扫码窗口的子进程，避免关闭用户打开的其他窗口。"""
    if window is None or window.poll() is not None:
        return
    try:
        window.terminate()
        try:
            window.wait(timeout=2)
        except subprocess.TimeoutExpired:
            window.kill()
            window.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        shutdown_notice("扫码窗口自动关闭失败，请手动关闭。")


def open_owner_workspace(url: str) -> None:
    """服务就绪后打开本机老板工作台，浏览器失败时保留已就绪的服务。"""
    command = ["open", "-a", "Google Chrome", url] if sys.platform == "darwin" else ["xdg-open", url]
    try:
        subprocess.run(command, check=True, timeout=8, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        shutdown_notice(f"未能自动打开老板工作台，请在浏览器访问 {url}")


def start_update_check(port: int, token: str) -> Thread | None:
    """按当前运行的 daemon 版本判断是否有新发布，查询故障不影响启动。"""
    if os.getenv("MAHJONG_WECHAT_UPDATE_CHECK", "1") == "0":
        return None
    _, status = get_json(port, "/v1/status", token)
    version = status.get("version")
    if not isinstance(version, dict) or version.get("product") != "agent-wechat":
        return None
    current = version.get("version")
    if not isinstance(current, str):
        return None
    worker = Thread(target=check_for_update, args=(current,), daemon=True)
    worker.start()
    return worker


class Stack:
    """只管理本次创建的进程；复用的服务由原启动方管理。"""

    def __init__(self) -> None:
        self.children: dict[str, subprocess.Popen] = {}
        self.stop_requested = False
        self.interruptible = True

    def request_stop(self, _signum, _frame) -> None:
        """只处理中断一次；登记子进程和关闭阶段将完成当前临界区。"""
        if not self.stop_requested:
            self.stop_requested = True
            if self.interruptible:
                raise KeyboardInterrupt

    def spawn(
        self, name: str, command: list[str], *, stdout: int | None = None, private_input: bytes | None = None,
    ) -> subprocess.Popen:
        """每个子服务使用单独的进程组，方便回收 npm 等启动包装器。"""
        self.interruptible = False
        try:
            child = subprocess.Popen(
                command, cwd=ROOT, start_new_session=True,
                stdin=subprocess.PIPE if private_input is not None else subprocess.DEVNULL,
                stdout=stdout,
            )
            self.children[name] = child
            if child.stdin is not None:
                with child.stdin as pipe:
                    pipe.write(private_input)
        finally:
            self.interruptible = True
        if self.stop_requested:
            raise KeyboardInterrupt
        return child

    def check_children(self) -> None:
        """就绪等待和运行期间都检测提前退出，避免遗留半套服务。"""
        for name, child in self.children.items():
            if child.poll() is not None:
                raise LaunchError(f"{name} 已退出（状态 {child.returncode}），请查看上方输出。")

    def wait_ready(self, name: str, check):
        """等待健康接口或登录状态，避免端口刚打开就报告已启动。"""
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            self.check_children()
            result = check()
            if result:
                return result
            time.sleep(0.25)
        raise LaunchError(f"等待 {name} 就绪超时。")

    def close(self) -> str:
        """按依赖倒序停止子进程，超时升级信号并区分强制退出与未确认退出。"""
        self.stop_requested = True
        self.interruptible = False
        waits = {"微信适配器": 120, "主 Agent": 20, "agent-wechat": 15, "微信登录": 8}
        result = "stopped"
        for name, child in reversed(self.children.items()):
            if child.poll() is not None:
                continue
            try:
                request_signal = signal.SIGINT if name in {"主 Agent", "微信登录"} else signal.SIGTERM
                try:
                    os.killpg(child.pid, request_signal)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=waits.get(name, 8))
                except subprocess.TimeoutExpired:
                    shutdown_notice(f"{name} 等待收尾超时，正在强制结束本次启动的进程组。")
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait(timeout=5)
                    if result == "stopped":
                        result = "forced"
            except (OSError, subprocess.TimeoutExpired):
                result = "failed"
                shutdown_notice(f"尚未确认 {name} 退出。")
        return result

    def login(self, command: list[str]) -> None:
        """优先复用保存的登录信任，二维码窗口随本次登录尝试结束。"""
        print("正在恢复 agent-wechat 登录。如需确认，请查看手机微信。", flush=True)
        with tempfile.TemporaryDirectory(prefix="mahjong-wechat-qr-") as directory:
            path = Path(directory) / "login.png"
            # auto 先尝试当前数据目录已有的设备信任，只有需要扫码时才会生成图片。
            child = self.spawn("微信登录", [*command, "auth", "login", "--strategy", "auto", "--qr-output", str(path)])
            versions: set[Path] = set()
            window = None
            latest = path
            try:
                while child.poll() is None:
                    # wx 自动更新过期二维码，每个版本写入不同文件。
                    images = {image for image in path.parent.glob("login*.png") if image.stat().st_size}
                    fresh = images - versions
                    if fresh:
                        latest = max(fresh, key=lambda image: image.stat().st_mtime_ns)
                        print("请用手机微信扫描打开的二维码并确认登录。", flush=True)
                        if os.getenv("MAHJONG_WECHAT_OPEN_QR", "1") != "0":
                            # 关闭过期窗口后再打开新码，停止信号不能打断新窗口的句柄登记。
                            self.interruptible = False
                            try:
                                close_qr(window)
                                window = show_qr(latest)
                            finally:
                                self.interruptible = True
                            if self.stop_requested:
                                raise KeyboardInterrupt
                        versions = images
                    if window is not None and window.poll() not in (None, 0):
                        print(f"请手动打开 {latest}", flush=True)
                        window = None
                    for name, service in self.children.items():
                        if name != "微信登录" and service.poll() is not None:
                            raise LaunchError(f"{name} 在微信登录期间退出。")
                    time.sleep(0.25)
                if child.returncode:
                    raise LaunchError("agent-wechat 登录未完成，请查看上方信息后重试。")
            finally:
                # 先收起二维码再删除临时图片，避免同时到达的停止信号中断窗口回收。
                self.interruptible = False
                try:
                    close_qr(window)
                    # 登录子进程若仍在等待，交给 close() 发送 SIGINT 取消尝试。
                    if child.poll() is not None:
                        self.children.pop("微信登录")
                finally:
                    self.interruptible = True
                if self.stop_requested:
                    raise KeyboardInterrupt


def _warn_if_wx_registry_points_outside_repo(data_dir: Path, repo_root: Path) -> None:
    """只读检查 wx registry.sqlite 的 profile_path/keys_file，发现指向仓库外部或缺失时告警。"""
    import sqlite3

    reg_path = data_dir / "registry.sqlite"
    if not reg_path.is_file():
        return
    try:
        resolved_root = repo_root.resolve()
        with sqlite3.connect(f"file:{reg_path}?mode=ro", uri=True, timeout=2.0) as conn:
            paths: list[tuple[str, str]] = []
            for row in conn.execute("SELECT id, profile_path FROM accounts WHERE removed_at IS NULL"):
                if row and row[1]:
                    paths.append((f"account:{row[0]}:profile_path", str(row[1])))
            for row in conn.execute("SELECT account_id, keys_file FROM account_settings"):
                if row and row[1]:
                    paths.append((f"account:{row[0]}:keys_file", str(row[1])))
        for label, raw_path in paths:
            target = Path(raw_path).expanduser()
            if not target.exists():
                print(f"[警告] agent-wechat {label} 指向不存在的路径：{raw_path}", file=sys.stderr)
                continue
            try:
                target.resolve().relative_to(resolved_root)
            except ValueError:
                print(
                    f"[警告] agent-wechat {label} 指向当前仓库外部路径：{raw_path}（清理外部目录时存在误删风险）",
                    file=sys.stderr,
                )
    except Exception:
        return


def start(stack: Stack, *, restore_switches: dict[str, bool] | None = None) -> None:
    """校验回环配置，并按账号在线、Runtime 就绪、适配器就绪的顺序启动。"""
    upstream = urlsplit(os.getenv("MAHJONG_AGENT_WECHAT_BASE_URL") or f"http://{HOST}:6174")
    if upstream.scheme != "http" or upstream.netloc != f"{HOST}:{upstream.port}" or upstream.path not in {"", "/"} or upstream.query or upstream.fragment:
        raise LaunchError("MAHJONG_AGENT_WECHAT_BASE_URL 必须是 http://127.0.0.1:端口。")
    wx_port = upstream.port
    runtime_port = int(os.getenv("MAHJONG_AGENT_PORT") or 8790)
    adapter_port = int(os.getenv("MAHJONG_AGENT_WECHAT_CONTROL_PORT") or 8792)
    if not wx_port or len({wx_port, runtime_port, adapter_port}) != 3 or not all(
        0 < port < 65536 for port in (wx_port, runtime_port, adapter_port)
    ):
        raise LaunchError("三个本机服务需配置各自独立的有效端口。")

    wx_url = f"http://{HOST}:{wx_port}"
    runtime_url = f"http://{HOST}:{runtime_port}"
    wx_existing = existing_listener(wx_port, "/health", ("status", "ok"))
    runtime_existing = existing_listener(runtime_port, "/api/health", ("runtime", "mahjong_agent_runtime"))
    adapter_existing = existing_listener(adapter_port, "/health", ("adapter", "agent-wechat"))
    if adapter_existing and (not wx_existing or not runtime_existing or adapter_existing.get("upstream_base_url") != wx_url):
        raise LaunchError("运行中的适配器与本次 Runtime 或 agent-wechat 配置不匹配。")

    data_dir = resolve_wechat_data_dir(wx_port)
    wx_token_path = local_path("MAHJONG_AGENT_WECHAT_TOKEN_FILE", data_dir / "api-token")
    runtime_token_path = local_path("MAHJONG_AGENT_API_TOKEN_PATH", ROOT / "data/runtime_api_token")
    wx_token = os.getenv("MAHJONG_AGENT_WECHAT_TOKEN", "").strip()
    runtime_token = os.getenv("MAHJONG_AGENT_API_TOKEN", "").strip()
    wx_bin = os.getenv("MAHJONG_WECHAT_WX_BIN") or shutil.which("wx")
    if not wx_bin:
        sibling_wx = ROOT.parent / "agent-wechat/packages/native-client-rust/target/release/wx"
        if sibling_wx.is_file() and os.access(sibling_wx, os.X_OK):
            wx_bin = str(sibling_wx)
    if wx_bin:
        wx_bin = os.path.expanduser(wx_bin)
    if not runtime_existing:
        require_runtime_model(ROOT / MODEL_ENV_NAME)
    node = resolve_node(stack) if not adapter_existing else None
    if not wx_existing and not wx_bin:
        wx_bin = bootstrap_tool("wx", stack)

    # 启动前自检 wx registry.sqlite，防止历史迁移残留的跨目录 profile_path/keys_file 被误删引发故障。
    _warn_if_wx_registry_points_outside_repo(data_dir, ROOT)

    if not wx_existing:
        # wx 持有旧目录的单写者锁，已被其他服务打开时会拒绝启动。
        args = [wx_bin, "serve", "--data-dir", str(data_dir), "--listen", f"{HOST}:{wx_port}"]
        server_config = os.getenv("MAHJONG_WECHAT_SERVER_CONFIG")
        if server_config:
            args.extend(["--server-config", str(Path(server_config).expanduser())])
        if wx_token:
            args.append("--token-stdin")
        elif wx_token_path != data_dir / "api-token" or wx_token_path.is_file():
            args.extend(["--token-file", str(wx_token_path)])
        stack.spawn("agent-wechat", args, private_input=(wx_token + "\n").encode() if wx_token else None)
        stack.wait_ready("agent-wechat", lambda: get_json(wx_port, "/health")[1].get("status") == "ok")
    wx_token = wx_token or read_token(wx_token_path)
    if not wx_token:
        raise LaunchError("找不到 agent-wechat API 令牌，请核对 MAHJONG_AGENT_WECHAT_TOKEN_FILE。")
    os.environ["AGENT_WECHAT_TOKEN"] = wx_token
    update_check = start_update_check(wx_port, wx_token)

    def accounts() -> list[dict]:
        """每次从守护进程读取账号状态，禁止用旧的登录结果启动适配器。"""
        status, payload = get_json(wx_port, "/v1/accounts", wx_token)
        items = payload.get("items")
        if status != 200 or not isinstance(items, list):
            raise LaunchError(f"无法读取 agent-wechat 账号（HTTP {status}），请核对服务地址和 API 令牌。")
        return items

    if runtime_existing and not verify_runtime(runtime_port, runtime_token_path, runtime_token):
        raise LaunchError("运行中的主 Agent 未接受本机配置的 API 令牌。")

    selected = os.getenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "").strip()
    account = select_account(accounts(), selected)
    if adapter_existing and (not account or adapter_existing.get("account_id") != account.get("id")):
        raise LaunchError("运行中的适配器使用了其他账号。")
    if account and account.get("connection") == "reconnecting":
        deadline = time.monotonic() + 10
        while account.get("connection") == "reconnecting" and time.monotonic() < deadline:
            stack.check_children()
            time.sleep(0.5)
            account = select_account(accounts(), account["id"])
            if not account:
                raise LaunchError("等待重连时，所选的微信账号已不存在。")
    if not account or not is_online(account):
        if not wx_bin:
            wx_bin = bootstrap_tool("wx", stack)
        command = [wx_bin, "--server", wx_url]
        if not account:
            alias = "mahjong-work"
            created = stack.spawn(
                "创建微信账号", [*command, "accounts", "create", "--alias", alias], stdout=subprocess.DEVNULL,
            )
            if created.wait(timeout=15):
                raise LaunchError("agent-wechat 账号创建失败。")
            stack.children.pop("创建微信账号")
            account = select_account(accounts(), alias)
            if not account:
                raise LaunchError("新建 agent-wechat 账号尚未注册。")
        account_id = account["id"]
        stack.login([*command, "--account", account_id])
        stack.wait_ready("微信账号", lambda: any(item.get("id") == account_id and is_online(item) for item in accounts()))

    account_id = account["id"]
    print("agent-wechat 已在线。", flush=True)
    os.environ.update({
        "MAHJONG_AGENT_PORT": str(runtime_port),
        "MAHJONG_AGENT_API_TOKEN_PATH": str(runtime_token_path),
        "MAHJONG_AGENT_WECHAT_TOKEN": wx_token,
        "MAHJONG_AGENT_WECHAT_BASE_URL": wx_url,
        "MAHJONG_AGENT_WECHAT_ACCOUNT": account_id,
        "MAHJONG_AGENT_WECHAT_RAW_ENDPOINT": f"{runtime_url}/api/channels/agent-wechat/raw",
        "MAHJONG_AGENT_WECHAT_CONTROL_HOST": HOST,
        "MAHJONG_AGENT_WECHAT_CONTROL_PORT": str(adapter_port),
        "MAHJONG_WECHATY_OUTBOUND_BASE_URL": f"http://{HOST}:{adapter_port}",
    })
    if not runtime_existing:
        control_token = os.getenv("MAHJONG_AGENT_WECHAT_CONTROL_TOKEN")
        if control_token:
            os.environ.setdefault("MAHJONG_WECHATY_OUTBOUND_TOKEN", control_token)
        stack.spawn("主 Agent", [sys.executable, "-u", "scripts/run_agent_app.py"])
        stack.wait_ready("主 Agent", lambda: get_json(runtime_port, "/api/health")[1].get("ok") is True)
        if not verify_runtime(runtime_port, runtime_token_path, runtime_token):
            raise LaunchError("主 Agent 的 API 令牌验证失败。")
    if not adapter_existing:
        stack.spawn("微信适配器", [node, ADAPTER])
        stack.wait_ready("微信适配器", lambda: get_json(adapter_port, "/health")[1].get("account_id") == account_id)
        if restore_switches and (
            restore_switches.get("send_channel_enabled") or restore_switches.get("auto_send_reply")
        ):
            control_token = os.getenv("MAHJONG_AGENT_WECHAT_CONTROL_TOKEN", "").strip()
            restored = restore_adapter_switches(adapter_port, restore_switches, token=control_token)
            print(
                f"已按热重启前状态恢复外发开关：send_channel_enabled={restored['send_channel_enabled']}，"
                f"auto_send_reply={restored['auto_send_reply']}。",
                flush=True,
            )

    workspace_url = f"{runtime_url}/"
    print(f"项目已就绪。老板工作台 {workspace_url}", flush=True)
    open_owner_workspace(workspace_url)
    if stack.children:
        print("选择「停止棋牌室运营」，或在启动窗口按 Ctrl-C。", flush=True)
    elif update_check is not None:
        # 复用现有整套服务时，留出短时间显示更新提示，再退出启动任务。
        update_check.join(timeout=5)
    while stack.children:
        stack.check_children()
        time.sleep(0.5)


def verify_runtime(port: int, token_path: Path, explicit_token: str) -> bool:
    """使用适配器将要用的令牌校验同一个 Runtime，首次请求可生成默认令牌。"""
    token = explicit_token or read_token(token_path)
    if not token:
        get_json(port, "/api/runtime")
        token = read_token(token_path)
    if os.getenv("MAHJONG_AGENT_WECHAT_AGENT_TOKEN", "").strip():
        token = os.environ["MAHJONG_AGENT_WECHAT_AGENT_TOKEN"].strip()
    return bool(token) and get_json(port, "/api/runtime", token)[0] == 200


def shutdown_notice(message: str) -> None:
    """终端已关闭时，日志写入失败不能阻止剩余子进程的回收。"""
    try:
        print(message, file=sys.stderr, flush=True)
    except OSError:
        pass


def main() -> int:
    """加载项目配置、持有启动锁，并在中断或失败时回收本次启动的服务。"""
    parser = argparse.ArgumentParser(description="启动、停止或热重启棋牌室运营服务。")
    parser.add_argument("--stop", action="store_true", help="通知当前启动器有序停止本次启动的服务。")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="热重启主 Agent 与微信适配器，并在重启后自动恢复原已开启的外发开关（冷启动仍默认关闭）。",
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    os.umask(0o077)
    if args.stop:
        return stop_running_stack()

    load_dotenv_defaults(ROOT / ".env.wechat-stack.local")
    load_dotenv_defaults(ROOT / ".env")
    restore_switches: dict[str, bool] | None = None
    if args.reload:
        adapter_port = int(os.getenv("MAHJONG_AGENT_WECHAT_CONTROL_PORT") or 8792)
        restore_switches = snapshot_adapter_switches(adapter_port)
        stop_running_stack()
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    stack = Stack()
    control = StopControl()
    for received_signal in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(received_signal, stack.request_stop)
    with LOCK_PATH.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("已有一个项目启动入口正在运行。", flush=True)
            return 0
        try:
            control.start()
            start(stack, restore_switches=restore_switches)
            exit_code = 0
        except KeyboardInterrupt:
            exit_code = 130
        except (LaunchError, OSError, ValueError, subprocess.SubprocessError) as error:
            shutdown_notice(f"启动失败：{error}")
            exit_code = 1
        finally:
            outcome = stack.close()
            try:
                control.finish(outcome)
            except OSError as error:
                shutdown_notice(f"停止回执清理失败：{error}")
            if stack.children and outcome != "failed":
                shutdown_notice("已停止本次启动的服务。")
    return 1 if outcome == "failed" else exit_code


if __name__ == "__main__":
    raise SystemExit(main())
