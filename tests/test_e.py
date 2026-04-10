from __future__ import annotations

import argparse
import asyncio
import contextlib
import fractions
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import grpc
import numpy as np
from aiortc import MediaStreamTrack, RTCIceCandidate, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from aiortc.sdp import candidate_from_sdp, candidate_to_sdp
from av import VideoFrame

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from artemis_orche.protos.cam import signaling_pb2 as cam_pb2
from artemis_orche.protos.cam import signaling_pb2_grpc as cam_pb2_grpc
from artemis_orche.protos.cv import common_pb2 as cve_common_pb2
from artemis_orche.protos.cv import webrtc_detector_pb2 as cve_pb2
from artemis_orche.protos.cv import webrtc_detector_pb2_grpc as cve_pb2_grpc
from artemis_orche.protos.pt import pitch_yaw_control_pb2 as pt_pb2
from artemis_orche.protos.pt import pitch_yaw_control_pb2_grpc as pt_pb2_grpc

PITCH_RANGE_RAD = np.pi / 2
HFOV_DEG = 100.0
SYNC_WAIT_SECONDS = 0.20
LATEST_DETECTION_HOLD_SECONDS = 0.50
MAX_PENDING_FRAMES = 120
MAX_PENDING_DETECTIONS = 240

KEY_LEFT = {81, 2424832}
KEY_UP = {82, 2490368}
KEY_RIGHT = {83, 2555904}
KEY_DOWN = {84, 2621440}
KEY_QUIT = {ord("q"), ord("Q"), 27}


@dataclass
class FramePacket:
    image: np.ndarray
    frame_id: int
    queued_at: float
    time_base: fractions.Fraction


@dataclass
class SharedState:
    target_pitch_rad: float = 0.0
    target_yaw_rad: float = 0.0
    manual_pitch_bias_rad: float = 0.0
    manual_yaw_bias_rad: float = 0.0
    feedback: pt_pb2.PitchYawFeedback | None = None
    command_index: int = 0
    feedback_index: int = 0
    latest_detection: cve_pb2.StreamDetectionsReply | None = None
    latest_detection_at: float = 0.0
    cam_frame_id: int = 0
    last_tracking_frame_id: int = -1
    pt_status: str = "idle"
    cam_status: str = "idle"
    cve_status: str = "idle"
    last_key: str = "none"
    last_frame_at: float = 0.0
    pt_error: str = ""
    cam_error: str = ""
    cve_error: str = ""
    track_enabled: bool = True
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)


class FrameRelayTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, fps: float = 30.0) -> None:
        super().__init__()
        self._fps = fps
        self._time_base = fractions.Fraction(1, max(1, round(fps)))
        self._queue: asyncio.Queue[FramePacket | None] = asyncio.Queue(maxsize=8)

    async def push_frame(self, image: np.ndarray, frame_id: int) -> None:
        packet = FramePacket(
            image=image.copy(),
            frame_id=frame_id,
            queued_at=time.monotonic(),
            time_base=self._time_base,
        )
        while True:
            try:
                self._queue.put_nowait(packet)
                return
            except asyncio.QueueFull:
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    return

    async def stop_track(self) -> None:
        with contextlib.suppress(asyncio.QueueFull):
            self._queue.put_nowait(None)

    async def recv(self) -> VideoFrame:
        packet = await self._queue.get()
        if packet is None:
            raise MediaStreamError
        frame = VideoFrame.from_ndarray(packet.image, format="bgr24")
        frame.pts = packet.frame_id
        frame.time_base = packet.time_base
        return frame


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


def cam_session_message(description: RTCSessionDescription) -> cam_pb2.SignalMessage:
    payload = cam_pb2.SessionDescription(type=description.type, sdp=description.sdp)
    if description.type == "offer":
        return cam_pb2.SignalMessage(offer=payload)
    if description.type == "answer":
        return cam_pb2.SignalMessage(answer=payload)
    raise ValueError(f"unsupported session description type: {description.type}")


def cam_message_to_description(message: cam_pb2.SignalMessage) -> RTCSessionDescription:
    which = message.WhichOneof("payload")
    if which not in {"offer", "answer"}:
        raise ValueError(f"message does not contain session description: {which}")
    payload = getattr(message, which)
    return RTCSessionDescription(sdp=payload.sdp, type=payload.type)


def cam_candidate_message(candidate: RTCIceCandidate) -> cam_pb2.SignalMessage:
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


def cam_message_to_candidate(message: cam_pb2.SignalMessage) -> RTCIceCandidate | None:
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


async def cam_signaling_writer(
    outgoing: asyncio.Queue[cam_pb2.SignalMessage | None],
) -> Any:
    while True:
        message = await outgoing.get()
        if message is None:
            return
        yield message


async def register_cam_local_ice_candidates(
    pc: RTCPeerConnection,
    outgoing: asyncio.Queue[cam_pb2.SignalMessage | None],
) -> None:
    @pc.on("icecandidate")
    def on_icecandidate(candidate: RTCIceCandidate | None) -> None:
        if candidate is None:
            asyncio.create_task(outgoing.put(cam_pb2.SignalMessage(end_of_candidates=True)))
            return
        asyncio.create_task(outgoing.put(cam_candidate_message(candidate)))


async def consume_cam_signaling(
    pc: RTCPeerConnection,
    incoming: Any,
    outgoing: asyncio.Queue[cam_pb2.SignalMessage | None],
) -> None:
    async for message in incoming:
        which = message.WhichOneof("payload")
        if which in {"offer", "answer"}:
            description = cam_message_to_description(message)
            await pc.setRemoteDescription(description)
            if description.type == "offer":
                answer = await pc.createAnswer()
                await pc.setLocalDescription(answer)
                await outgoing.put(cam_session_message(pc.localDescription))
        elif which in {"candidate", "end_of_candidates"}:
            await pc.addIceCandidate(cam_message_to_candidate(message))
        elif which == "close":
            break


def apply_key_adjustment(state: SharedState, key_code: int, step_rad: float) -> None:
    if key_code in KEY_LEFT:
        state.manual_yaw_bias_rad += step_rad
        state.last_key = "left"
    elif key_code in KEY_RIGHT:
        state.manual_yaw_bias_rad -= step_rad
        state.last_key = "right"
    elif key_code in KEY_UP:
        state.manual_pitch_bias_rad += step_rad
        state.last_key = "up"
    elif key_code in KEY_DOWN:
        state.manual_pitch_bias_rad -= step_rad
        state.last_key = "down"
    else:
        return

    state.manual_pitch_bias_rad, state.manual_yaw_bias_rad = clamp_pitch_yaw(
        state.manual_pitch_bias_rad,
        state.manual_yaw_bias_rad,
    )


def draw_crosshair(image: np.ndarray) -> None:
    height, width = image.shape[:2]
    cx = width // 2
    cy = height // 2
    color = (255, 0, 0)
    cv2.line(image, (cx - 18, cy), (cx + 18, cy), color, 2, cv2.LINE_AA)
    cv2.line(image, (cx, cy - 18), (cx, cy + 18), color, 2, cv2.LINE_AA)
    cv2.circle(image, (cx, cy), 4, color, -1, cv2.LINE_AA)


def pick_detection_point(
    reply: cve_pb2.StreamDetectionsReply | None,
) -> tuple[tuple[int, int] | None, cve_common_pb2.Detection | None]:
    if reply is None or not reply.detections:
        return None, None

    best = max(reply.detections, key=lambda det: det.score)
    geom = best.geometry
    if geom.HasField("box"):
        cx = int((geom.box.x_min + geom.box.x_max) * 0.5)
        cy = int((geom.box.y_min + geom.box.y_max) * 0.5)
        return (cx, cy), best
    if geom.HasField("point"):
        return (int(geom.point.x), int(geom.point.y)), best
    if geom.HasField("circle"):
        return (int(geom.circle.center.x), int(geom.circle.center.y)), best
    return None, best


def compute_tracking_target(
    state: SharedState,
    detection_point: tuple[int, int],
    frame_shape: tuple[int, int, int],
) -> tuple[float, float]:
    height, width = frame_shape[:2]
    cx = width * 0.5
    cy = height * 0.5
    px, py = detection_point

    hfov_rad = np.deg2rad(HFOV_DEG)
    vfov_rad = 2.0 * np.arctan(np.tan(hfov_rad * 0.5) * (height / width))
    x_norm = (px - cx) / max(cx, 1.0)
    y_norm = (py - cy) / max(cy, 1.0)
    yaw_offset_rad = np.arctan(x_norm * np.tan(hfov_rad * 0.5))
    pitch_offset_rad = np.arctan(y_norm * np.tan(vfov_rad * 0.5))

    base_pitch = (
        state.feedback.state.pitch.position_rad if state.feedback is not None else state.target_pitch_rad
    )
    base_yaw = (
        state.feedback.state.yaw.position_rad if state.feedback is not None else state.target_yaw_rad
    )
    target_pitch = base_pitch - pitch_offset_rad + state.manual_pitch_bias_rad
    target_yaw = base_yaw - yaw_offset_rad + state.manual_yaw_bias_rad
    return clamp_pitch_yaw(float(target_pitch), float(target_yaw))


def overlay_status(
    image: np.ndarray,
    state: SharedState,
    display_reply: cve_pb2.StreamDetectionsReply | None,
    sync_status: str,
) -> np.ndarray:
    rendered = image.copy()
    draw_crosshair(rendered)

    detection_point, best_det = pick_detection_point(display_reply)
    if detection_point is not None:
        px, py = detection_point
        cv2.circle(rendered, (px, py), 10, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(rendered, (px, py), 12, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(
            rendered,
            (rendered.shape[1] // 2, rendered.shape[0] // 2),
            (px, py),
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if best_det is not None:
            cv2.putText(
                rendered,
                f"{best_det.class_name} {best_det.score:.3f}",
                (px + 14, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

    lines = [
        "q/ESC: quit  arrows: trim tracking bias",
        f"target pitch={format_deg(state.target_pitch_rad)} deg yaw={format_deg(state.target_yaw_rad)} deg",
        (
            f"manual bias pitch={format_deg(state.manual_pitch_bias_rad)} deg "
            f"yaw={format_deg(state.manual_yaw_bias_rad)} deg"
        ),
        f"pt={state.pt_status} cam={state.cam_status} cve={state.cve_status} sync={sync_status}",
    ]
    if state.feedback is not None:
        lines.append(
            "feedback pitch="
            f"{format_deg(state.feedback.state.pitch.position_rad)} deg yaw="
            f"{format_deg(state.feedback.state.yaw.position_rad)} deg"
        )
    if best_det is not None:
        lines.append(f"tracking {best_det.class_name} score={best_det.score:.3f}")
    if state.pt_error:
        lines.append(f"pt_error={state.pt_error}")
    if state.cam_error:
        lines.append(f"cam_error={state.cam_error}")
    if state.cve_error:
        lines.append(f"cve_error={state.cve_error}")

    y = 28
    for line in lines:
        cv2.putText(rendered, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(rendered, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        y += 28
    return rendered


async def pt_command_stream(state: SharedState, send_hz: float) -> Any:
    interval = 1.0 / send_hz
    while not state.stop_event.is_set():
        state.command_index += 1
        state.pt_status = "sending"
        yield build_position_command(state.target_pitch_rad, state.target_yaw_rad)
        await asyncio.sleep(interval)


async def run_pt_client(pt_address: str, state: SharedState, send_hz: float) -> None:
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


async def run_cve_client(
    cve_address: str,
    relay_track: FrameRelayTrack,
    state: SharedState,
    score_threshold: float,
) -> None:
    channel = grpc.aio.insecure_channel(cve_address)
    stub = cve_pb2_grpc.WebRtcDetectorEngineStub(channel)
    state.cve_status = "connecting"

    reply = await stub.CreateStream(
        cve_pb2.CreateStreamRequest(
            config=cve_common_pb2.StreamConfig(
                video_codec="vp8",
                score_threshold=score_threshold,
            )
        )
    )

    pc = RTCPeerConnection()
    pc.addTrack(relay_track)
    try:
        await pc.setRemoteDescription(
            RTCSessionDescription(sdp=reply.offer.sdp, type=reply.offer.type)
        )
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        while pc.iceGatheringState != "complete":
            await asyncio.sleep(0.1)

        update_reply = await stub.UpdateStream(
            cve_pb2.StreamSignal(
                stream_id=reply.stream_id,
                answer=cve_pb2.SessionDescription(
                    type=pc.localDescription.type,
                    sdp=pc.localDescription.sdp,
                ),
            )
        )

        for ice_candidate in update_reply.ice_candidates:
            await pc.addIceCandidate(
                RTCIceCandidate(
                    candidate=ice_candidate.candidate,
                    sdpMid=ice_candidate.sdp_mid or None,
                    sdpMLineIndex=ice_candidate.sdp_mline_index,
                )
            )

        state.cve_status = "streaming"
        async for det_reply in stub.StreamDetections(
            cve_pb2.StreamDetectionsRequest(stream_id=reply.stream_id)
        ):
            if det_reply.detections:
                state.latest_detection = det_reply
                state.latest_detection_at = time.monotonic()
    except Exception as exc:
        state.cve_error = repr(exc)
        raise
    finally:
        await relay_track.stop_track()
        await pc.close()
        await channel.close()


async def preview_remote_track(
    track: Any,
    relay_track: FrameRelayTrack,
    state: SharedState,
    key_step_rad: float,
    window_name: str,
) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    pending_frames: OrderedDict[int, FramePacket] = OrderedDict()

    while not state.stop_event.is_set():
        try:
            frame = await asyncio.wait_for(track.recv(), timeout=5.0)
        except (asyncio.TimeoutError, MediaStreamError):
            state.cam_error = "video frame timeout"
            state.stop_event.set()
            break

        image = frame.to_ndarray(format="bgr24")
        state.last_frame_at = time.monotonic()
        state.cam_frame_id += 1
        frame_id = state.cam_frame_id
        packet = FramePacket(
            image=image,
            frame_id=frame_id,
            queued_at=time.monotonic(),
            time_base=fractions.Fraction(1, 30),
        )
        pending_frames[frame_id] = packet
        while len(pending_frames) > MAX_PENDING_FRAMES:
            pending_frames.popitem(last=False)

        await relay_track.push_frame(image, frame_id)

        while pending_frames:
            sync_id, current_packet = next(iter(pending_frames.items()))
            latest_reply = state.latest_detection
            latest_age = time.monotonic() - state.latest_detection_at if latest_reply is not None else 999.0

            display_reply = None
            sync_status = "waiting"
            if latest_reply is not None and latest_reply.frame_id == sync_id:
                display_reply = latest_reply
                sync_status = "synced"
            elif time.monotonic() - current_packet.queued_at >= SYNC_WAIT_SECONDS:
                if latest_reply is not None and latest_age <= LATEST_DETECTION_HOLD_SECONDS:
                    display_reply = latest_reply
                    sync_status = "fallback"
                else:
                    sync_status = "missing"
            else:
                break

            pending_frames.pop(sync_id, None)
            detection_point, _ = pick_detection_point(display_reply)
            if (
                state.track_enabled
                and detection_point is not None
                and display_reply is not None
                and display_reply.frame_id != state.last_tracking_frame_id
            ):
                state.target_pitch_rad, state.target_yaw_rad = compute_tracking_target(
                    state,
                    detection_point,
                    current_packet.image.shape,
                )
                state.last_tracking_frame_id = display_reply.frame_id

            rendered = overlay_status(current_packet.image, state, display_reply, sync_status)
            cv2.imshow(window_name, rendered)
            key_code = cv2.waitKeyEx(1)
            if key_code in KEY_QUIT:
                state.stop_event.set()
                break
            apply_key_adjustment(state, key_code, key_step_rad)
            if sync_status == "waiting":
                break

    cv2.destroyWindow(window_name)


async def run_cam_client(
    cam_address: str,
    relay_track: FrameRelayTrack,
    state: SharedState,
    key_step_rad: float,
) -> None:
    outgoing: asyncio.Queue[cam_pb2.SignalMessage | None] = asyncio.Queue()
    preview_task: asyncio.Task[None] | None = None
    track_ready = asyncio.Event()

    async with grpc.aio.insecure_channel(cam_address) as channel:
        stub = cam_pb2_grpc.SignalingServiceStub(channel)
        signal_call = stub.Signal(cam_signaling_writer(outgoing))
        pc = RTCPeerConnection()
        state.cam_status = "connecting"
        await register_cam_local_ice_candidates(pc, outgoing)
        pc.addTransceiver("video", direction="recvonly")

        @pc.on("track")
        def on_track(track: Any) -> None:
            nonlocal preview_task
            if track.kind != "video":
                return
            state.cam_status = "previewing"
            track_ready.set()
            preview_task = asyncio.create_task(
                preview_remote_track(track, relay_track, state, key_step_rad, "Artemis Tracker")
            )

        signaling_task = asyncio.create_task(consume_cam_signaling(pc, signal_call, outgoing))
        try:
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)
            await outgoing.put(cam_session_message(pc.localDescription))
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
    cve_host: str,
    cve_port: int,
    send_hz: float,
    key_step_deg: float,
    score_threshold: float,
) -> None:
    state = SharedState()
    key_step_rad = np.deg2rad(key_step_deg)
    relay_track = FrameRelayTrack(fps=30.0)

    cam_task = asyncio.create_task(
        run_cam_client(f"{cam_host}:{cam_port}", relay_track, state, key_step_rad)
    )
    pt_task = asyncio.create_task(run_pt_client(f"{pt_host}:{pt_port}", state, send_hz))
    cve_task = asyncio.create_task(
        run_cve_client(f"{cve_host}:{cve_port}", relay_track, state, score_threshold)
    )

    done, pending = await asyncio.wait(
        {cam_task, pt_task, cve_task},
        return_when=asyncio.FIRST_EXCEPTION,
    )

    for task in done:
        exc = task.exception()
        if exc is not None:
            state.stop_event.set()
            for pending_task in pending:
                pending_task.cancel()
            raise exc

    state.stop_event.set()
    for pending_task in pending:
        pending_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pending_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preview cam, run CVE detection, and track detections with PT.",
    )
    parser.add_argument("--cam-host", default="192.168.1.26")
    parser.add_argument("--cam-port", type=int, default=50051)
    parser.add_argument("--pt-host", default="192.168.1.26")
    parser.add_argument("--pt-port", type=int, default=50052)
    parser.add_argument("--cve-host", default="192.168.1.24")
    parser.add_argument("--cve-port", type=int, default=50051)
    parser.add_argument("--send-hz", type=float, default=20.0)
    parser.add_argument("--key-step-deg", type=float, default=1.5)
    parser.add_argument("--score-threshold", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(
        run_combined_client(
            cam_host=args.cam_host,
            cam_port=args.cam_port,
            pt_host=args.pt_host,
            pt_port=args.pt_port,
            cve_host=args.cve_host,
            cve_port=args.cve_port,
            send_hz=args.send_hz,
            key_step_deg=args.key_step_deg,
            score_threshold=args.score_threshold,
        )
    )


if __name__ == "__main__":
    main()
