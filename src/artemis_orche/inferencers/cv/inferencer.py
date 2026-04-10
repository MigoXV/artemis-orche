from __future__ import annotations

import asyncio
import contextlib
import fractions
import queue
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import av
import cv2
import grpc
from aiortc import MediaStreamTrack, RTCIceCandidate, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from av import VideoFrame

from artemis_orche.protos.cv import common_pb2
from artemis_orche.protos.cv import webrtc_detector_pb2 as pb2
from artemis_orche.protos.cv import webrtc_detector_pb2_grpc as pb2_grpc

DetectionHandler = Callable[[pb2.StreamDetectionsReply], Awaitable[None] | None]


class FrameRelayTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, fps: float = 30.0) -> None:
        super().__init__()
        self._time_base = fractions.Fraction(1, max(1, round(fps)))
        self._queue: asyncio.Queue[tuple[Any, int] | None] = asyncio.Queue(maxsize=8)

    async def push_frame(self, image: Any, frame_id: int) -> None:
        while True:
            try:
                self._queue.put_nowait((image.copy(), frame_id))
                return
            except asyncio.QueueFull:
                with contextlib.suppress(asyncio.QueueEmpty):
                    self._queue.get_nowait()

    async def close_track(self) -> None:
        with contextlib.suppress(asyncio.QueueFull):
            self._queue.put_nowait(None)

    async def recv(self) -> VideoFrame:
        packet = await self._queue.get()
        if packet is None:
            raise MediaStreamError
        image, frame_id = packet
        frame = VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts = frame_id
        frame.time_base = self._time_base
        return frame


class VideoFileTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, video_path: Path):
        super().__init__()
        self._container = av.open(str(video_path))
        self._frames = self._container.decode(video=0)
        stream = self._container.streams.video[0]
        self._fps = float(stream.average_rate or 30)
        self._time_base = fractions.Fraction(1, max(1, round(self._fps)))
        self._frame_index = 0
        self.display_queue: queue.Queue[Any] = queue.Queue(maxsize=4)
        self._start = time.time()

    async def recv(self) -> VideoFrame:
        try:
            av_frame = next(self._frames)
        except StopIteration as exc:
            self.stop()
            raise MediaStreamError from exc
        wait = (self._start + self._frame_index / self._fps) - time.time()
        if wait > 0:
            await asyncio.sleep(wait)
        image = av_frame.to_ndarray(format="bgr24")
        with contextlib.suppress(queue.Full):
            self.display_queue.put_nowait(image.copy())
        frame = VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts = self._frame_index
        frame.time_base = self._time_base
        self._frame_index += 1
        return frame

    def stop(self) -> None:
        super().stop()
        if self._container is not None:
            self._container.close()
            self._container = None


def pick_detection_point(reply: pb2.StreamDetectionsReply | None) -> tuple[tuple[int, int] | None, Any]:
    if reply is None or not reply.detections:
        return None, None
    det = max(reply.detections, key=lambda item: item.score)
    geom = det.geometry
    if geom.HasField("box"):
        return (int((geom.box.x_min + geom.box.x_max) * 0.5), int((geom.box.y_min + geom.box.y_max) * 0.5)), det
    if geom.HasField("point"):
        return (int(geom.point.x), int(geom.point.y)), det
    if geom.HasField("circle"):
        return (int(geom.circle.center.x), int(geom.circle.center.y)), det
    return None, det


async def run_detector(
    address: str,
    track: MediaStreamTrack,
    stop_event: asyncio.Event,
    *,
    score_threshold: float = 0.0,
    on_detection: DetectionHandler | None = None,
) -> None:
    channel = grpc.aio.insecure_channel(address)
    stub = pb2_grpc.WebRtcDetectorEngineStub(channel)
    pc = RTCPeerConnection()
    pc.addTrack(track)
    try:
        reply = await stub.CreateStream(
            pb2.CreateStreamRequest(config=common_pb2.StreamConfig(video_codec="vp8", score_threshold=score_threshold))
        )
        await pc.setRemoteDescription(RTCSessionDescription(sdp=reply.offer.sdp, type=reply.offer.type))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        while pc.iceGatheringState != "complete":
            await asyncio.sleep(0.1)
        update = await stub.UpdateStream(
            pb2.StreamSignal(
                stream_id=reply.stream_id,
                answer=pb2.SessionDescription(type=pc.localDescription.type, sdp=pc.localDescription.sdp),
            )
        )
        for item in update.ice_candidates:
            await pc.addIceCandidate(
                RTCIceCandidate(
                    candidate=item.candidate,
                    sdpMid=item.sdp_mid or None,
                    sdpMLineIndex=item.sdp_mline_index,
                )
            )
        async for det_reply in stub.StreamDetections(pb2.StreamDetectionsRequest(stream_id=reply.stream_id)):
            if on_detection is not None:
                result = on_detection(det_reply)
                if asyncio.iscoroutine(result):
                    await result
            if stop_event.is_set():
                break
    finally:
        stop_event.set()
        if isinstance(track, FrameRelayTrack):
            await track.close_track()
        await pc.close()
        await channel.close()


async def run_video_detector_demo(
    address: str,
    video_path: Path,
    *,
    score_threshold: float = 0.0,
    title: str = "detector demo",
) -> None:
    stop_event = asyncio.Event()
    track = VideoFileTrack(video_path)
    latest: pb2.StreamDetectionsReply | None = None
    lock = threading.Lock()
    display_fps_text = "Display FPS: --.-"
    display_counter = 0
    display_window_start = time.perf_counter()
    detection_fps_text = "Detection FPS: --.-"
    detection_counter = 0
    detection_window_start = time.perf_counter()

    def on_detection(reply: pb2.StreamDetectionsReply) -> None:
        nonlocal latest, detection_counter, detection_fps_text, detection_window_start
        detection_counter += 1
        now = time.perf_counter()
        elapsed = now - detection_window_start
        if elapsed >= 1.0:
            detection_fps_text = f"Detection FPS: {detection_counter / elapsed:.1f}"
            detection_counter = 0
            detection_window_start = now
        with lock:
            latest = reply

    task = asyncio.create_task(run_detector(address, track, stop_event, score_threshold=score_threshold, on_detection=on_detection))
    try:
        while not stop_event.is_set():
            try:
                image = track.display_queue.get_nowait()
            except queue.Empty:
                image = None
            if image is not None:
                display_counter += 1
                now = time.perf_counter()
                elapsed = now - display_window_start
                if elapsed >= 1.0:
                    display_fps_text = f"Display FPS: {display_counter / elapsed:.1f}"
                    display_counter = 0
                    display_window_start = now
                with lock:
                    reply = latest
                if reply:
                    for det in reply.detections:
                        if det.geometry.HasField("box"):
                            box = det.geometry.box
                            x1, y1, x2, y2 = map(int, [box.x_min, box.y_min, box.x_max, box.y_max])
                            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            anchor = (x1, max(20, y1 - 8))
                        elif det.geometry.HasField("point"):
                            px, py = int(det.geometry.point.x), int(det.geometry.point.y)
                            cv2.circle(image, (px, py), 8, (0, 0, 255), -1)
                            cv2.circle(image, (px, py), 10, (255, 255, 255), 2)
                            anchor = (px + 12, max(20, py - 8))
                        elif det.geometry.HasField("circle"):
                            cx, cy = int(det.geometry.circle.center.x), int(det.geometry.circle.center.y)
                            radius = max(1, int(det.geometry.circle.radius))
                            cv2.circle(image, (cx, cy), radius, (0, 0, 255), 2)
                            anchor = (cx + radius + 8, max(20, cy - 8))
                        else:
                            continue
                        cv2.putText(image, f"{det.class_name} {det.score:.3f}", anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.putText(image, display_fps_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(image, detection_fps_text, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow(title, image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_event.set()
                break
            await asyncio.sleep(0.001 if image is None else 0)
    finally:
        stop_event.set()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, grpc.RpcError):
            await task
        cv2.destroyAllWindows()
