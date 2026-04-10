from __future__ import annotations

"""gRPC 客户端联调脚本：异步发送位置命令并打印服务端反馈。"""

import argparse
import asyncio
import os
from pathlib import Path
import sys
import time
import traceback
from collections.abc import AsyncIterator

import grpc
import numpy as np
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

PITCH_RANGE_RAD = np.pi / 2

from artemis_orche.protos.pt import pitch_yaw_control_pb2 as pb2
from artemis_orche.protos.pt import pitch_yaw_control_pb2_grpc as pb2_grpc


class DashboardState:
    """维护实时 TUI 所需的最新命令和反馈快照。"""

    def __init__(self) -> None:
        self.command_index = 0
        self.command_text = "None"
        self.feedback_index = 0
        self.feedback: pb2.PitchYawFeedback | None = None
        self.status = "idle"
        self.rpc_error = ""
        self.final_error = ""
        self.updated_at = time.time()


def print_exception(exc: BaseException, *, context: str) -> None:
    print(f"[error] {context}: {exc!r}", file=sys.stderr)
    if isinstance(exc, grpc.aio.AioRpcError):
        print(f"[error] grpc code: {exc.code()}", file=sys.stderr)
        print(f"[error] grpc details: {exc.details()}", file=sys.stderr)
        print(
            f"[error] grpc debug_error_string: {exc.debug_error_string()}",
            file=sys.stderr,
        )
    traceback.print_exc()


def format_array_deg(value: np.ndarray | None) -> str:
    if value is None:
        return "None"
    return np.array2string(np.rad2deg(value), precision=2, suppress_small=True)


def format_scalar_deg(value_rad: float) -> str:
    return f"{np.rad2deg(value_rad):.2f}"


def validate_command(command: np.ndarray) -> np.ndarray:
    target = np.asarray(command, dtype=np.float64)
    if target.shape != (2,):
        raise ValueError(f"expected command shape (2,), got {target.shape}")

    pitch = float(target[0])
    yaw = float(target[1])
    if not 0.0 <= pitch <= PITCH_RANGE_RAD:
        raise ValueError(f"pitch must be within [0, pi/2], got {pitch}")
    if not -np.pi <= yaw < np.pi:
        raise ValueError(f"yaw must be within [-pi, pi), got {yaw}")

    return target.copy()


def build_demo_waypoints() -> list[np.ndarray]:
    commands = [
        np.array([0.25, 0.00], dtype=np.float64),
        np.array([0.25, -0.80], dtype=np.float64),
        np.array([0.50, 0.00], dtype=np.float64),
        np.array([0.90, 1.20], dtype=np.float64),
        np.array([1.20, 2.80], dtype=np.float64),
        np.array([1.00, 3.00], dtype=np.float64),
        np.array([0.00, 0.00], dtype=np.float64),
    ]
    return [validate_command(command) for command in commands]


def build_demo_commands(
    update_hz: float = 5.0,
    segment_duration_sec: float = 1.0,
) -> tuple[list[np.ndarray], float]:
    if update_hz <= 0.0:
        raise ValueError(f"update_hz must be > 0, got {update_hz}")
    if segment_duration_sec <= 0.0:
        raise ValueError(
            f"segment_duration_sec must be > 0, got {segment_duration_sec}"
        )

    waypoints = build_demo_waypoints()
    interval_sec = 1.0 / update_hz
    steps_per_segment = max(1, int(round(segment_duration_sec * update_hz)))
    commands = [waypoints[0].copy()]

    for start, end in zip(waypoints[:-1], waypoints[1:], strict=True):
        for step in range(1, steps_per_segment + 1):
            alpha = step / steps_per_segment
            command = ((1.0 - alpha) * start) + (alpha * end)
            commands.append(validate_command(command))

    return commands, interval_sec


def build_position_command(target: np.ndarray) -> pb2.PitchYawCommand:
    command = validate_command(target)
    return pb2.PitchYawCommand(
        timestamp_ns=time.time_ns(),
        mode=pb2.CONTROL_MODE_POSITION,
        position=pb2.PositionCommand(
            pitch_rad=float(command[0]),
            yaw_rad=float(command[1]),
        ),
    )


def _format_mode(mode: int) -> str:
    try:
        return pb2.ControlMode.Name(mode)
    except ValueError:
        return str(mode)


def _build_overview_table(state: DashboardState) -> Table:
    table = Table(expand=True)
    table.add_column("overview", style="cyan", no_wrap=True)
    table.add_column("value", style="white")
    table.add_row("status", state.status)
    table.add_row("command_index", str(state.command_index))
    table.add_row("latest_command", state.command_text)
    table.add_row("feedback_index", str(state.feedback_index))
    if state.rpc_error:
        table.add_row("rpc_error", state.rpc_error)
    return table


def _build_feedback_table(state: DashboardState) -> Table:
    table = Table(expand=True)
    table.add_column("feedback", style="cyan", no_wrap=True)
    table.add_column("value", style="white")
    if state.feedback is None:
        table.add_row("timestamp_ns", "None")
        table.add_row("active_mode", "None")
        table.add_row("latest_state", "None")
        table.add_row("pitch_oor", "None")
        table.add_row("faulted", "None")
        table.add_row("last_error", "None")
        return table

    feedback = state.feedback
    latest_state = np.array(
        [feedback.state.pitch.position_rad, feedback.state.yaw.position_rad],
        dtype=np.float64,
    )
    fault_style = "bold red" if feedback.is_faulted else "green"
    table.add_row("timestamp_ns", str(feedback.state.timestamp_ns))
    table.add_row("active_mode", _format_mode(feedback.state.active_mode))
    table.add_row("latest_state", f"{format_array_deg(latest_state)} deg")
    table.add_row("pitch_oor", str(feedback.pitch_out_of_range))
    table.add_row("faulted", Text(str(feedback.is_faulted), style=fault_style))
    table.add_row(
        "last_error",
        Text(feedback.last_error or "None", style="bold red" if feedback.last_error else "white"),
    )
    return table


def _build_motor_table(state: DashboardState) -> Table:
    table = Table(expand=True)
    table.add_column("motor", style="cyan", no_wrap=True)
    table.add_column("position_deg", justify="right")
    table.add_column("velocity_deg_per_sec", justify="right")
    table.add_column("current", justify="right")
    table.add_column("voltage", justify="right")
    table.add_column("temperature", justify="right")

    if state.feedback is None:
        table.add_row("pitch", "-", "-", "-", "-", "-")
        table.add_row("yaw", "-", "-", "-", "-", "-")
        return table

    pitch_state = motor_state_to_array(state.feedback.state.pitch)
    yaw_state = motor_state_to_array(state.feedback.state.yaw)
    table.add_row(
        "pitch",
        format_scalar_deg(float(pitch_state[0])),
        format_scalar_deg(float(pitch_state[1])),
        f"{float(pitch_state[2]):.4f}",
        f"{float(pitch_state[3]):.4f}",
        f"{float(pitch_state[4]):.4f}",
    )
    table.add_row(
        "yaw",
        format_scalar_deg(float(yaw_state[0])),
        format_scalar_deg(float(yaw_state[1])),
        f"{float(yaw_state[2]):.4f}",
        f"{float(yaw_state[3]):.4f}",
        f"{float(yaw_state[4]):.4f}",
    )
    return table


def render_dashboard(state: DashboardState) -> Layout:
    """构造 rich dashboard，用于实时刷新显示。"""

    dashboard_header = (
        f"Artemis PT gRPC Monitor  host={os.getenv('COMPUTERNAME', '')}  "
        f"updated={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(state.updated_at))}"
    )
    root = Layout()
    root.split_column(
        Layout(Panel(Text(dashboard_header, style="bold white")), size=3),
        Layout(name="body"),
    )
    root["body"].split_column(
        Layout(Panel(_build_overview_table(state), title="Overview"), size=9),
        Layout(Panel(_build_feedback_table(state), title="Feedback"), size=11),
        Layout(Panel(_build_motor_table(state), title="Motor Telemetry")),
    )
    return root


async def command_request_stream(
    commands: list[np.ndarray],
    interval_sec: float,
    dashboard: DashboardState,
    live: Live,
) -> AsyncIterator[pb2.PitchYawCommand]:
    for index, command in enumerate(commands, start=1):
        dashboard.command_index = index
        dashboard.command_text = (
            f"[{format_scalar_deg(float(command[0]))}, "
            f"{format_scalar_deg(float(command[1]))}] deg"
        )
        dashboard.status = "sending"
        dashboard.updated_at = time.time()
        live.update(render_dashboard(dashboard))
        yield build_position_command(command)
        if index < len(commands):
            await asyncio.sleep(interval_sec)

    dashboard.status = "command stream completed"
    dashboard.updated_at = time.time()
    live.update(render_dashboard(dashboard))


def motor_state_to_array(motor_state: pb2.MotorState) -> np.ndarray:
    return np.array(
        [
            motor_state.position_rad,
            motor_state.velocity_rad_per_sec,
            motor_state.current,
            motor_state.voltage,
            motor_state.temperature,
        ],
        dtype=np.float64,
    )


async def read_feedback_stream(
    call: grpc.aio.StreamStreamCall,
    *,
    observe_limit: int,
    observe_after_done_sec: float,
    send_done: asyncio.Event,
    dashboard: DashboardState,
    live: Live,
) -> None:
    command_finished_at: float | None = None
    index = 0

    try:
        async for feedback in call:
            index += 1
            dashboard.feedback_index = index
            dashboard.feedback = feedback
            dashboard.status = "streaming feedback"
            dashboard.updated_at = time.time()
            live.update(render_dashboard(dashboard))

            if observe_limit > 0 and index >= observe_limit:
                dashboard.status = "observe limit reached"
                dashboard.updated_at = time.time()
                live.update(render_dashboard(dashboard))
                call.cancel()
                return

            if feedback.is_faulted:
                dashboard.status = "faulted"
                dashboard.final_error = feedback.last_error or "feedback reported fault"
                dashboard.updated_at = time.time()
                live.update(render_dashboard(dashboard))
                print(
                    "[error] feedback reported fault: "
                    f"last_error={feedback.last_error!r}",
                    file=sys.stderr,
                )
                return

            if send_done.is_set():
                if command_finished_at is None:
                    command_finished_at = time.monotonic()
                elif time.monotonic() - command_finished_at >= observe_after_done_sec:
                    dashboard.status = "observe-after-done timeout"
                    dashboard.updated_at = time.time()
                    live.update(render_dashboard(dashboard))
                    call.cancel()
                    return
    except Exception as exc:
        print_exception(exc, context="read_feedback_stream")
        raise


async def run_client(
    *,
    host: str,
    port: int,
    update_hz: float,
    segment_duration: float,
    observe_limit: int,
    observe_after_done_sec: float,
    screen: bool,
) -> None:
    commands, interval_sec = build_demo_commands(
        update_hz=update_hz,
        segment_duration_sec=segment_duration,
    )
    send_done = asyncio.Event()
    dashboard = DashboardState()
    dashboard.status = "connecting"
    dashboard.updated_at = time.time()
    address = f"{host}:{port}"

    with Live(
        render_dashboard(dashboard),
        refresh_per_second=10,
        screen=screen,
        transient=False,
    ) as live:
        async with grpc.aio.insecure_channel(address) as channel:
            stub = pb2_grpc.PitchYawControlServiceStub(channel)

            async def request_stream() -> AsyncIterator[pb2.PitchYawCommand]:
                try:
                    async for command in command_request_stream(
                        commands,
                        interval_sec,
                        dashboard,
                        live,
                    ):
                        yield command
                except Exception as exc:
                    print_exception(exc, context="request_stream")
                    raise
                finally:
                    send_done.set()

            call = stub.StreamControl(request_stream())
            try:
                await read_feedback_stream(
                    call,
                    observe_limit=observe_limit,
                    observe_after_done_sec=observe_after_done_sec,
                    send_done=send_done,
                    dashboard=dashboard,
                    live=live,
                )
            except grpc.aio.AioRpcError as exc:
                dashboard.status = "rpc error"
                dashboard.rpc_error = f"code={exc.code()} details={exc.details()}"
                dashboard.final_error = dashboard.rpc_error
                dashboard.updated_at = time.time()
                live.update(render_dashboard(dashboard))
                print_exception(exc, context="run_client")
                raise
            except Exception as exc:
                dashboard.status = "unexpected error"
                dashboard.rpc_error = repr(exc)
                dashboard.final_error = dashboard.rpc_error
                dashboard.updated_at = time.time()
                live.update(render_dashboard(dashboard))
                print_exception(exc, context="run_client")
                raise

    if dashboard.final_error:
        print(f"[final-error] {dashboard.final_error}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send smooth position commands to the gRPC motor driver service.",
    )
    parser.add_argument("--host", default="192.168.1.26")
    parser.add_argument("--port", type=int, default=50052)
    parser.add_argument("--update-hz", type=float, default=5.0)
    parser.add_argument("--segment-duration", type=float, default=1.0)
    parser.add_argument("--observe-limit", type=int, default=0)
    parser.add_argument("--observe-after-done", type=float, default=1.0)
    parser.add_argument(
        "--screen",
        action="store_true",
        help="Use rich alternate-screen TUI. Disabled by default for easier debugging.",
    )
    args = parser.parse_args()

    try:
        asyncio.run(
            run_client(
                host=args.host,
                port=args.port,
                update_hz=args.update_hz,
                segment_duration=args.segment_duration,
                observe_limit=args.observe_limit,
                observe_after_done_sec=args.observe_after_done,
                screen=args.screen,
            )
        )
    except Exception as exc:
        print_exception(exc, context="main")
        raise


if __name__ == "__main__":
    main()
