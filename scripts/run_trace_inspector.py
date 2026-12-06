"""启动本地 Trace 人工排查工作台，或导出离线 HTML 快照 / 写入外部 AI 分析。

使用方式：
1. 启动交互式 Web 工作台（默认只监听 127.0.0.1）：
   `PYTHONPATH=src .venv/bin/python scripts/run_trace_inspector.py --port 8765`
2. 导出当前失败案例离线静态 HTML（可双击直接看）：
   `PYTHONPATH=src .venv/bin/python scripts/run_trace_inspector.py --export-html runtime_data/trace_inspector_snapshot.html`
3. 命令行直接用系统 DS 分析指定案例（可用于批处理或自动化）：
   `PYTHONPATH=src .venv/bin/python scripts/run_trace_inspector.py --analyze-ds <case_id>`
"""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from trace_inspector import (  # noqa: E402
    DEFAULT_ANALYSIS_DIR,
    DEFAULT_ENV_FILE,
    DEFAULT_RUNTIME_ROOT,
    detect_analyzer_capabilities,
    load_adhoc_trace_detail,
    load_case_detail,
    render_dashboard_html,
    run_cli_analysis,
    run_configured_llm_analysis,
    save_analysis_entry,
    scan_cases,
)


def make_handler(
    *,
    runtime_root: Path,
    analysis_dir: Path,
    env_file: Path = DEFAULT_ENV_FILE,
) -> type[BaseHTTPRequestHandler]:
    """构建绑定指定运行目录与分析缓存目录的 HTTP 请求处理器类。"""

    class TraceInspectorHandler(BaseHTTPRequestHandler):
        """提供只读 Trace 浏览接口与按需触发的多 AI 分析接口。"""

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            """精简控制台请求日志，避免刷屏。"""
            sys.stderr.write(f"[trace-inspector] {self.address_string()} - {format % args}\n")

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_text: str, status: int = HTTPStatus.OK) -> None:
            body = html_text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0 or length > 2 * 1024 * 1024:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {}

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path in {"/", "/index.html"}:
                self._send_html(render_dashboard_html())
                return

            if path == "/api/capabilities":
                self._send_json({"ok": True, "capabilities": detect_analyzer_capabilities(env_file=env_file)})
                return

            if path == "/api/cases":
                only_failed = (query.get("only_failed", ["false"])[0].lower() in {"1", "true", "yes"})
                limit = min(max(int(query.get("limit", ["150"])[0]), 1), 400)
                cases = scan_cases(
                    runtime_root=runtime_root,
                    analysis_dir=analysis_dir,
                    only_failed=only_failed,
                    limit=limit,
                )
                self._send_json({"ok": True, "cases": cases})
                return

            if path == "/api/case":
                case_id = (query.get("id") or [""])[0].strip()
                if not case_id:
                    self._send_json({"ok": False, "error": "缺少参数 id"}, HTTPStatus.BAD_REQUEST)
                    return
                detail = load_case_detail(case_id, runtime_root=runtime_root, analysis_dir=analysis_dir)
                if detail is None:
                    self._send_json({"ok": False, "error": f"未找到案例：{case_id}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"ok": True, **detail})
                return

            if path == "/api/adhoc":
                raw_path = (query.get("path") or [""])[0].strip()
                trace_id = (query.get("trace_id") or [None])[0]
                if not raw_path:
                    self._send_json({"ok": False, "error": "缺少 trace 文件路径 path"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    detail = load_adhoc_trace_detail(raw_path, trace_id=trace_id, analysis_dir=analysis_dir)
                except (FileNotFoundError, PermissionError) as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"ok": True, **detail})
                return

            self._send_json({"ok": False, "error": "未找到接口"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            body = self._read_json_body()

            if path == "/api/analyze":
                provider = str(body.get("provider") or "configured_llm").strip().lower()
                case_id = str(body.get("case_id") or "").strip()
                adhoc_path = str(body.get("adhoc_path") or "").strip()
                try:
                    if adhoc_path:
                        detail = load_adhoc_trace_detail(adhoc_path, analysis_dir=analysis_dir)
                        case_id = detail["case"]["id"]
                    else:
                        detail = load_case_detail(case_id, runtime_root=runtime_root, analysis_dir=analysis_dir)
                    if detail is None:
                        self._send_json({"ok": False, "error": f"未找到案例：{case_id}"}, HTTPStatus.NOT_FOUND)
                        return
                    if provider in {"configured_llm", "deepseek"}:
                        entry = run_configured_llm_analysis(
                            case_id, detail["trace"], analysis_dir=analysis_dir, env_file=env_file
                        )
                    elif provider in {"antigravity", "codex", "external"}:
                        entry = run_cli_analysis(provider, case_id, detail["trace"], analysis_dir=analysis_dir)
                    else:
                        self._send_json({"ok": False, "error": f"不支持的分析来源：{provider}"}, HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json({"ok": True, "analysis": entry})
                except Exception as exc:  # noqa: BLE001
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if path == "/api/analyses/save":
                case_id = str(body.get("case_id") or "").strip()
                provider = str(body.get("provider") or "").strip().lower()
                markdown = str(body.get("markdown") or "").strip()
                model_label = str(body.get("model_label") or provider).strip()
                if not case_id or not provider or not markdown:
                    self._send_json(
                        {"ok": False, "error": "case_id、provider、markdown 均不能为空"},
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                try:
                    entry = save_analysis_entry(
                        case_id,
                        provider,
                        markdown=markdown,
                        model_label=model_label,
                        mode="manual_import",
                        analysis_dir=analysis_dir,
                    )
                    self._send_json({"ok": True, "analysis": entry})
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            self._send_json({"ok": False, "error": "未找到接口"}, HTTPStatus.NOT_FOUND)

    return TraceInspectorHandler


def export_static_snapshot(
    output_path: Path,
    *,
    runtime_root: Path,
    analysis_dir: Path,
    env_file: Path = DEFAULT_ENV_FILE,
    limit: int = 30,
) -> Path:
    """导出包含当前失败案例解析结果与已存 AI 分析的离线单文件 HTML 快照。"""
    cases = scan_cases(runtime_root=runtime_root, analysis_dir=analysis_dir, only_failed=True, limit=limit)
    details: dict[str, Any] = {}
    for c in cases:
        detail = load_case_detail(c["id"], runtime_root=runtime_root, analysis_dir=analysis_dir)
        if detail is not None:
            details[c["id"]] = detail
    bootstrap = {
        "static_mode": True,
        "capabilities": detect_analyzer_capabilities(env_file=env_file),
        "cases": cases,
        "details": details,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_dashboard_html(bootstrap), encoding="utf-8")
    return output_path


def main() -> int:
    """解析命令行参数并启动本地工作台、导出静态快照或执行单案例模型分析。"""
    parser = argparse.ArgumentParser(description="麻将馆 Agent Trace 人工排查与多 AI 独立分析工作台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1（仅本机可访问）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口，默认 8765")
    parser.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME_ROOT, help="评测数据根目录")
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR, help="AI 分析缓存目录")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="模型配置文件路径（默认 .env）")
    parser.add_argument("--export-html", type=Path, default=None, help="导出离线单文件 HTML 快照路径并退出")
    parser.add_argument("--analyze", "--analyze-ds", dest="analyze", default=None, help="使用已配置 API 模型分析指定 case_id 并输出 JSON")
    args = parser.parse_args()

    if args.analyze:
        detail = load_case_detail(args.analyze, runtime_root=args.runtime_root, analysis_dir=args.analysis_dir)
        if detail is None:
            print(json.dumps({"ok": False, "error": f"未找到案例：{args.analyze}"}, ensure_ascii=False))
            return 1
        entry = run_configured_llm_analysis(
            args.analyze, detail["trace"], analysis_dir=args.analysis_dir, env_file=args.env_file
        )
        print(json.dumps({"ok": True, "analysis": entry}, ensure_ascii=False, indent=2))
        return 0

    if args.export_html:
        out = export_static_snapshot(
            args.export_html,
            runtime_root=args.runtime_root,
            analysis_dir=args.analysis_dir,
            env_file=args.env_file,
        )
        print(f"已导出离线排查页面：{out}")
        return 0

    handler_cls = make_handler(
        runtime_root=args.runtime_root,
        analysis_dir=args.analysis_dir,
        env_file=args.env_file,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"Trace 排查工作台已启动：http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
