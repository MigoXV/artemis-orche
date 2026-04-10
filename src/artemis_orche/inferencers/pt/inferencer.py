from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

import grpc
import numpy as np

from artemis_orche.protos.pt import pitch_yaw_control_pb2 as pb2
from artemis_orche.protos.pt import pitch_yaw_control_pb2_grpc as pb2_grpc

PITCH_RANGE_RAD = np.pi / 2
TargetGetter = Callable[[], tuple[float, float]]
FeedbackHandler = Callable[[pb2.PitchYawFeedback], Awaitable[None] | None]


def clamp_pitch_yaw(pitch_rad: float, yaw_rad: float) -> tuple[float, float]:
    pitch = min(max(float(pitch_rad), 0.0), PITCH_RANGE_RAD)
    yaw = ((float(yaw_rad) + np.pi) % (2 * np.pi)) - np.pi
    return pitch, -np.pi if yaw == np.pi else yaw


def build_position_command(pitch_rad: float, yaw_rad: float) -> pb2.PitchYawCommand:
    pitch_rad, yaw_rad = clamp_pitch_yaw(pitch_rad, yaw_rad)
    return pb2.PitchYawCommand(
        timestamp_ns=time.time_ns(),
        mode=pb2.CONTROL_MODE_POSITION,
        position=pb2.PositionCommand(pitch_rad=pitch_rad, yaw_rad=yaw_rad),
    )


def build_demo_commands(update_hz: float = 5.0, segment_duration_sec: float = 1.0) -> tuple[list[tuple[float, float]], float]:
    waypoints = [(0.25, 0.00), (0.25, -0.80), (0.50, 0.00), (0.90, 1.20), (1.20, 2.80), (1.00, 3.00), (0.00, 0.00)]
    steps = max(1, int(round(segment_duration_sec * update_hz)))
    interval = 1.0 / update_hz
    commands = [waypoints[0]]
    for (sp, sy), (ep, ey) in zip(waypoints[:-1], waypoints[1:]):
        for step in range(1, steps + 1):
            alpha = step / steps
            commands.append(clamp_pitch_yaw((1 - alpha) * sp + alpha * ep, (1 - alpha) * sy + alpha * ey))
    return commands, interval


async def run_pt_stream(
    address: str,
    get_target: TargetGetter,
    stop_event: asyncio.Event,
    *,
    send_hz: float = 20.0,
    on_feedback: FeedbackHandler | None = None,
) -> None:
    async def request_stream():
        interval = 1.0 / send_hz
        while not stop_event.is_set():
            yield build_position_command(*get_target())
            await asyncio.sleep(interval)

    async with grpc.aio.insecure_channel(address) as channel:
        call = pb2_grpc.PitchYawControlServiceStub(channel).StreamControl(request_stream())
        async for feedback in call:
            if on_feedback is not None:
                result = on_feedback(feedback)
                if asyncio.iscoroutine(result):
                    await result
            if feedback.is_faulted:
                stop_event.set()
                break


async def run_pt_demo(
    address: str,
    *,
    update_hz: float = 5.0,
    segment_duration: float = 1.0,
) -> None:
    commands, interval = build_demo_commands(update_hz, segment_duration)

    async def request_stream():
        for pitch, yaw in commands:
            yield build_position_command(pitch, yaw)
            await asyncio.sleep(interval)

    async with grpc.aio.insecure_channel(address) as channel:
        async for feedback in pb2_grpc.PitchYawControlServiceStub(channel).StreamControl(request_stream()):
            print(
                f"mode={pb2.ControlMode.Name(feedback.state.active_mode)} "
                f"pitch={np.rad2deg(feedback.state.pitch.position_rad):.2f} "
                f"yaw={np.rad2deg(feedback.state.yaw.position_rad):.2f} "
                f"faulted={feedback.is_faulted}"
            )
            if feedback.is_faulted:
                break
