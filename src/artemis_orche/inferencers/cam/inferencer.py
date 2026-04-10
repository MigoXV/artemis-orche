from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import Awaitable, Callable
from typing import Any

import grpc
from aiortc import RTCIceCandidate, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from aiortc.sdp import candidate_from_sdp, candidate_to_sdp

from artemis_orche.protos.cam import signaling_pb2 as pb2
from artemis_orche.protos.cam import signaling_pb2_grpc as pb2_grpc

FrameHandler = Callable[[Any], Awaitable[None] | None]


def _session_message(description: RTCSessionDescription) -> pb2.SignalMessage:
    payload = pb2.SessionDescription(type=description.type, sdp=description.sdp)
    return pb2.SignalMessage(offer=payload) if description.type == "offer" else pb2.SignalMessage(answer=payload)


def _message_to_description(message: pb2.SignalMessage) -> RTCSessionDescription:
    payload = getattr(message, message.WhichOneof("payload"))
    return RTCSessionDescription(sdp=payload.sdp, type=payload.type)


def _candidate_message(candidate: RTCIceCandidate) -> pb2.SignalMessage:
    return pb2.SignalMessage(
        candidate=pb2.IceCandidate(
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


def _message_to_candidate(message: pb2.SignalMessage) -> RTCIceCandidate | None:
    if message.WhichOneof("payload") == "end_of_candidates":
        return None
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


async def _writer(outgoing: asyncio.Queue[pb2.SignalMessage | None]):
    while True:
        message = await outgoing.get()
        if message is None:
            return
        yield message


async def run_cam_receiver(
    address: str,
    on_frame: FrameHandler,
    stop_event: asyncio.Event,
    *,
    frame_timeout: float = 5.0,
) -> None:
    outgoing: asyncio.Queue[pb2.SignalMessage | None] = asyncio.Queue()
    track_ready = asyncio.Event()
    frame_task: asyncio.Task[None] | None = None

    async with grpc.aio.insecure_channel(address) as channel:
        stub = pb2_grpc.SignalingServiceStub(channel)
        signal_call = stub.Signal(_writer(outgoing))
        pc = RTCPeerConnection()

        pc.addTransceiver("video", direction="recvonly")

        @pc.on("icecandidate")
        def on_icecandidate(candidate: RTCIceCandidate | None) -> None:
            if candidate is None:
                return
            asyncio.create_task(outgoing.put(_candidate_message(candidate)))

        @pc.on("track")
        def on_track(track: Any) -> None:
            nonlocal frame_task
            if track.kind != "video":
                return
            track_ready.set()

            async def consume() -> None:
                while not stop_event.is_set():
                    try:
                        frame = await asyncio.wait_for(track.recv(), timeout=frame_timeout)
                    except (asyncio.TimeoutError, MediaStreamError):
                        stop_event.set()
                        return
                    image = frame.to_ndarray(format="bgr24")
                    result = on_frame(image)
                    if inspect.isawaitable(result):
                        await result

            frame_task = asyncio.create_task(consume())

        async def signaling_loop() -> None:
            async for message in signal_call:
                which = message.WhichOneof("payload")
                if which in {"offer", "answer"}:
                    description = _message_to_description(message)
                    await pc.setRemoteDescription(description)
                    if description.type == "offer":
                        answer = await pc.createAnswer()
                        await pc.setLocalDescription(answer)
                        await outgoing.put(_session_message(pc.localDescription))
                elif which == "candidate":
                    await pc.addIceCandidate(_message_to_candidate(message))
                elif which == "end_of_candidates":
                    continue
                elif which == "close":
                    break

        signaling_task = asyncio.create_task(signaling_loop())
        try:
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)
            await outgoing.put(_session_message(pc.localDescription))
            await asyncio.wait_for(track_ready.wait(), timeout=15.0)
            while not stop_event.is_set():
                await asyncio.sleep(0.05)
        finally:
            stop_event.set()
            await outgoing.put(pb2.SignalMessage(close=pb2.CloseSessionRequest()))
            await asyncio.sleep(0.1)
            await outgoing.put(None)
            signaling_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, grpc.aio.AioRpcError):
                await signaling_task
            if frame_task is not None:
                frame_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await frame_task
            await pc.close()
