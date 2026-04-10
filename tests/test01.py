from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import grpc
import numpy as np
from aiortc import RTCIceCandidate, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from aiortc.sdp import candidate_from_sdp, candidate_to_sdp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from artemis_orche.protos.cam import signaling_pb2 as cam_pb2
from artemis_orche.protos.cam import signaling_pb2_grpc as cam_pb2_grpc
from artemis_orche.protos.pt import pitch_yaw_control_pb2 as pt_pb2
from artemis_orche.protos.pt import pitch_yaw_control_pb2_grpc as pt_pb2_grpc

PITCH_RANGE_RAD = np.pi / 2
YAW_MIN_RAD = -np.pi
YAW_MAX_RAD = np.pi

KEY_LEFT = {81, 2424832}
KEY_UP = {82, 2490368}
KEY_RIGHT = {83, 2555904}
KEY_DOWN = {84, 2621440}
KEY_QUIT = {ord("q"), ord("Q"), 27}


@dataclass
class SharedState:
    target_pitch_rad: float = 0.0
    target_yaw_rad: float = 0.0
    feedback: pt_pb2.PitchYawFeedback | None = None
    command_index: int = 0
    feedback_index: int = 0
    pt_status: str = "idle"
    cam_status: str = "idle"
    last_key: str = "none"
    last_frame_at: float = 0.0
    pt_error: str = ""
    cam_error: str = ""
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)


def clamp_pitch_yaw(pitch_rad: float, yaw_rad: float) -> tuple[float, float]:
    clamped_pitch = min(max(pitch_rad, 0.0), PITCH_RANGE_RAD)
    wrapped_yaw = ((yaw_rad + np.pi) % (2 * np.pi)) - np.pi
    if wrapped_yaw == np.pi:
        wrapped_yaw = -np.pi
    return clamped_pitch, wrapped_yaw


def format_deg(value_rad: float) -> str:
    return f"{np.rad2deg(value_rad):.1f}"


def build_position_command(pitch_rad: float, yaw_rad: float) -> pt_pb2.PitchYawCommand:
    pitch_rad, yaw_rad = clamp_pitch_yaw(pitch_rad, yaw_rad)
    return pt_pb2.PitchYawCommand(
        timestamp_ns=time.time_ns(),
        mode=pt_pb2.CONTROL_MODE_POSITION,
        position=pt_pb2.PositionCommand(
            pitch_rad=float(pitch_rad),
            yaw_rad=float(yaw_rad),
        ),
    )


def session_message(description: RTCSessionDescription) -> cam_pb2.SignalMessage:
    payload = cam_pb2.SessionDescription(type=description.type, sdp=description.sdp)
    if description.type == "offer":
        return cam_pb2.SignalMessage(offer=payload)
    if description.type == "answer":
        return cam_pb2.SignalMessage(answer=payload)
    raise ValueError(f"unsupported session description type: {description.type}")


def message_to_description(message: cam_pb2.SignalMessage) -> RTCSessionDescription:
    which = message.WhichOneof("payload")
    if which not in {"offer", "answer"}:
        raise ValueError(f"message does not contain session description: {which}")
    payload = getattr(message, which)
    return RTCSessionDescription(sdp=payload.sdp, type=payload.type)


def candidate_message(candidate: RTCIceCandidate) -> cam_pb2.SignalMessage:
    return cam_pb2.SignalMessage(
        candidate=cam_pb2.IceCandidate(
            foundation=candidate.foundation,
            component=candidate.component,
            protocol=candidate.protocol,
            priority=candidate.priority,
            ip=candidate.ip,
            port=candidate.port,
            type=candidate.type,
            related_address=candidate.relatedAddress or "",
            related_port=candidate.relatedPort or 0,
            sdp_mid=candidate.sdpMid or "",
            sdp_mline_index=candidate.sdpMLineIndex or 0,
            tcp_type=candidate.tcpType or "",
        )
    )


def message_to_candidate(message: cam_pb2.SignalMessage) -> RTCIceCandidate | None:
    which = message.WhichOneof("payload")
    if which == "end_of_candidates":
        return None
    if which != "candidate":
        raise ValueError("message does not contain candidate payload")

    payload = message.candidate
    candidate = candidate_from_sdp(
        candidate_to_sdp(
            RTCIceCandidate(
                foundation=payload.foundation,
                component=payload.component,
                protocol=payload.protocol,
                priority=payload.priority,
                ip=payload.ip,
                port=payload.port,
                type=payload.type,
                relatedAddress=payload.related_address or None,
                relatedPort=payload.related_port or None,
                sdpMid=payload.sdp_mid or None,
                sdpMLineIndex=payload.sdp_mline_index,
                tcpType=payload.tcp_type or None,
            )
        )
    )
    candidate.sdpMid = payload.sdp_mid or None
    candidate.sdpMLineIndex = payload.sdp_mline_index
    return candidate


async def signaling_writer(
    outgoing: asyncio.Queue[cam_pb2.SignalMessage | None],
) -> Any:
    while True:
        message = await outgoing.get()
        if message is None:
            return
        yield message


async def register_local_ice_candidates(
    pc: RTCPeerConnection,
    outgoing: asyncio.Queue[cam_pb2.SignalMessage | None],
) -> None:
    @pc.on("icecandidate")
    def on_icecandidate(candidate: RTCIceCandidate | None) -> None:
        if candidate is None:
            asyncio.create_task(outgoing.put(cam_pb2.SignalMessage(end_of_candidates=True)))
            return
        asyncio.create_task(outgoing.put(candidate_message(candidate)))


async def consume_signaling(
    pc: RTCPeerConnection,
    incoming: Any,
    outgoing: asyncio.Queue[cam_pb2.SignalMessage | None],
) -> None:
    async for message in incoming:
        which = message.WhichOneof("payload")
        if which in {"offer", "answer"}:
            description = message_to_description(message)
            await pc.setRemoteDescription(description)
            if description.type == "offer":
                answer = await pc.createAnswer()
                await pc.setLocalDescription(answer)
                await outgoing.put(session_message(pc.localDescription))
        elif which in {"candidate", "end_of_candidates"}:
            await pc.addIceCandidate(message_to_candidate(message))
        elif which == "close":
            break


def apply_key_to_target(state: SharedState, key_code: int, step_rad: float) -> None:
    pitch = state.target_pitch_rad
    yaw = state.target_yaw_rad

    if key_code in KEY_LEFT:
        yaw += step_rad
        state.last_key = "left"
    elif key_code in KEY_RIGHT:
        yaw -= step_rad
        state.last_key = "right"
    elif key_code in KEY_UP:
        pitch += step_rad
        state.last_key = "up"
    elif key_code in KEY_DOWN:
        pitch -= step_rad
        state.last_key = "down"
    else:
        return

    state.target_pitch_rad, state.target_yaw_rad = clamp_pitch_yaw(pitch, yaw)


def overlay_status(image: np.ndarray, state: SharedState) -> np.ndarray:
    lines = [
        "Arrow keys: move PT    q/ESC: quit",
        f"target pitch={format_deg(state.target_pitch_rad)} deg  yaw={format_deg(state.target_yaw_rad)} deg",
        f"pt={state.pt_status}  cam={state.cam_status}  key={state.last_key}",
    ]
    if state.feedback is not None:
        lines.append(
            "feedback pitch="
            f"{format_deg(state.feedback.state.pitch.position_rad)} deg  yaw="
            f"{format_deg(state.feedback.state.yaw.position_rad)} deg"
        )
        lines.append(
            f"faulted={state.feedback.is_faulted}  pitch_oor={state.feedback.pitch_out_of_range}"
        )
    if state.pt_error:
        lines.append(f"pt_error={state.pt_error}")
    if state.cam_error:
        lines.append(f"cam_error={state.cam_error}")

    rendered = image.copy()
    y = 28
    for line in lines:
        cv2.putText(
            rendered,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            rendered,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 28
    return rendered


async def preview_remote_track(
    track: Any,
    state: SharedState,
    key_step_rad: float,
    window_name: str,
) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    while not state.stop_event.is_set():
        try:
            frame = await asyncio.wait_for(track.recv(), timeout=5.0)
        except (asyncio.TimeoutError, MediaStreamError):
            state.cam_error = "video frame timeout"
            state.stop_event.set()
            break

        image = frame.to_ndarray(format="bgr24")
        state.last_frame_at = time.monotonic()
        image = overlay_status(image, state)
        cv2.imshow(window_name, image)
        key_code = cv2.waitKeyEx(1)
        if key_code in KEY_QUIT:
            state.stop_event.set()
            break
        apply_key_to_target(state, key_code, key_step_rad)

    cv2.destroyWindow(window_name)


async def pt_command_stream(
    state: SharedState,
    send_hz: float,
) -> Any:
    interval = 1.0 / send_hz
    while not state.stop_event.is_set():
        state.command_index += 1
        state.pt_status = "sending"
        yield build_position_command(state.target_pitch_rad, state.target_yaw_rad)
        await asyncio.sleep(interval)


async def run_pt_client(
    pt_address: str,
    state: SharedState,
    send_hz: float,
) -> None:
    async with grpc.aio.insecure_channel(pt_address) as channel:
        stub = pt_pb2_grpc.PitchYawControlServiceStub(channel)
        call = stub.StreamControl(pt_command_stream(state, send_hz))
        async for feedback in call:
            state.feedback_index += 1
            state.feedback = feedback
            state.pt_status = "streaming"
            if feedback.is_faulted:
                state.pt_error = feedback.last_error or "feedback reported fault"
                state.stop_event.set()
                break


async def run_cam_client(
    cam_address: str,
    state: SharedState,
    key_step_rad: float,
) -> None:
    outgoing: asyncio.Queue[cam_pb2.SignalMessage | None] = asyncio.Queue()
    preview_task: asyncio.Task[None] | None = None
    track_ready = asyncio.Event()

    async with grpc.aio.insecure_channel(cam_address) as channel:
        stub = cam_pb2_grpc.SignalingServiceStub(channel)
        signal_call = stub.Signal(signaling_writer(outgoing))
        pc = RTCPeerConnection()
        state.cam_status = "connecting"
        await register_local_ice_candidates(pc, outgoing)
        pc.addTransceiver("video", direction="recvonly")

        @pc.on("track")
        def on_track(track: Any) -> None:
            nonlocal preview_task
            if track.kind != "video":
                return
            state.cam_status = "previewing"
            track_ready.set()
            preview_task = asyncio.create_task(
                preview_remote_track(track, state, key_step_rad, "Artemis Cam + PT")
            )

        signaling_task = asyncio.create_task(consume_signaling(pc, signal_call, outgoing))
        try:
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)
            await outgoing.put(session_message(pc.localDescription))
            await asyncio.wait_for(track_ready.wait(), timeout=15.0)
            if preview_task is not None:
                await preview_task
        finally:
            state.stop_event.set()
            await outgoing.put(cam_pb2.SignalMessage(close=cam_pb2.CloseSessionRequest()))
            await asyncio.sleep(0.2)
            await outgoing.put(None)
            signaling_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await signaling_task
            if preview_task is not None:
                preview_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await preview_task
            await pc.close()
            cv2.destroyAllWindows()


async def run_combined_client(
    cam_host: str,
    cam_port: int,
    pt_host: str,
    pt_port: int,
    send_hz: float,
    key_step_deg: float,
) -> None:
    state = SharedState()
    key_step_rad = np.deg2rad(key_step_deg)
    cam_address = f"{cam_host}:{cam_port}"
    pt_address = f"{pt_host}:{pt_port}"

    cam_task = asyncio.create_task(run_cam_client(cam_address, state, key_step_rad))
    pt_task = asyncio.create_task(run_pt_client(pt_address, state, send_hz))

    done, pending = await asyncio.wait(
        {cam_task, pt_task},
        return_when=asyncio.FIRST_EXCEPTION,
    )

    for task in done:
        exc = task.exception()
        if exc is not None:
            state.stop_event.set()
            for pending_task in pending:
                pending_task.cancel()
            raise exc

    if cam_task in done and not state.stop_event.is_set():
        state.stop_event.set()

    for pending_task in pending:
        pending_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pending_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preview remote camera while controlling PT with keyboard arrows.",
    )
    parser.add_argument("--cam-host", default="192.168.1.26")
    parser.add_argument("--cam-port", type=int, default=50051)
    parser.add_argument("--pt-host", default="192.168.1.26")
    parser.add_argument("--pt-port", type=int, default=50052)
    parser.add_argument("--send-hz", type=float, default=20.0)
    parser.add_argument("--key-step-deg", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(
        run_combined_client(
            cam_host=args.cam_host,
            cam_port=args.cam_port,
            pt_host=args.pt_host,
            pt_port=args.pt_port,
            send_hz=args.send_hz,
            key_step_deg=args.key_step_deg,
        )
    )


if __name__ == "__main__":
    main()
