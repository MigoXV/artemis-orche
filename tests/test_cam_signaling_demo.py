from __future__ import annotations

import argparse
import asyncio
import contextlib
import time
from collections.abc import AsyncIterator

import cv2
import grpc
from aiortc import RTCIceCandidate, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from aiortc.sdp import candidate_from_sdp, candidate_to_sdp

from artemis_orche.protos.cam import signaling_pb2 as pb2
from artemis_orche.protos.cam import signaling_pb2_grpc as pb2_grpc


def session_message(description: RTCSessionDescription) -> pb2.SignalMessage:
    payload = pb2.SessionDescription(type=description.type, sdp=description.sdp)
    if description.type == "offer":
        return pb2.SignalMessage(offer=payload)
    if description.type == "answer":
        return pb2.SignalMessage(answer=payload)
    raise ValueError(f"unsupported session description type: {description.type}")


def message_to_description(message: pb2.SignalMessage) -> RTCSessionDescription:
    which = message.WhichOneof("payload")
    if which not in {"offer", "answer"}:
        raise ValueError(f"message does not contain session description: {which}")
    payload = getattr(message, which)
    return RTCSessionDescription(sdp=payload.sdp, type=payload.type)


def candidate_message(candidate: RTCIceCandidate) -> pb2.SignalMessage:
    if not isinstance(candidate, RTCIceCandidate):
        raise TypeError(f"expected RTCIceCandidate, got {type(candidate)!r}")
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


def message_to_candidate(message: pb2.SignalMessage) -> RTCIceCandidate | None:
    if message.WhichOneof("payload") == "end_of_candidates":
        return None
    if message.WhichOneof("payload") != "candidate":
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


async def register_local_ice_candidates(
    pc: RTCPeerConnection,
    outgoing: asyncio.Queue[pb2.SignalMessage | None],
) -> None:
    @pc.on("icecandidate")
    def on_icecandidate(candidate: RTCIceCandidate | None) -> None:
        if candidate is None:
            asyncio.create_task(outgoing.put(pb2.SignalMessage(end_of_candidates=True)))
            return
        asyncio.create_task(outgoing.put(candidate_message(candidate)))


async def signaling_writer(
    outgoing: asyncio.Queue[pb2.SignalMessage | None],
) -> AsyncIterator[pb2.SignalMessage]:
    while True:
        message = await outgoing.get()
        if message is None:
            return
        yield message


async def consume_signaling(
    pc: RTCPeerConnection,
    incoming: AsyncIterator[pb2.SignalMessage],
    outgoing: asyncio.Queue[pb2.SignalMessage | None],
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
            candidate = message_to_candidate(message)
            await pc.addIceCandidate(candidate)
        elif which == "close":
            break


async def preview_client(
    signaling_address: str,
    duration: float,
) -> None:
    outgoing: asyncio.Queue[pb2.SignalMessage | None] = asyncio.Queue()
    stop_event = asyncio.Event()
    track_ready = asyncio.Event()
    preview_task: asyncio.Task[None] | None = None

    async with grpc.aio.insecure_channel(signaling_address) as channel:
        stub = pb2_grpc.SignalingServiceStub(channel)
        signal_call = stub.Signal(signaling_writer(outgoing))
        pc = RTCPeerConnection()
        await register_local_ice_candidates(pc, outgoing)
        pc.addTransceiver("video", direction="recvonly")

        @pc.on("track")
        def on_track(track) -> None:
            nonlocal preview_task
            if track.kind != "video":
                return
            track_ready.set()
            preview_task = asyncio.create_task(
                preview_remote_track(
                    track=track,
                    stop_event=stop_event,
                    window_name="Artemis Camera Preview",
                    duration=duration,
                )
            )

        try:
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)
            await outgoing.put(session_message(pc.localDescription))
            signaling_task = asyncio.create_task(
                consume_signaling(pc, signal_call, outgoing)
            )
            await asyncio.wait_for(track_ready.wait(), timeout=15.0)
            if preview_task is not None:
                await preview_task
            await outgoing.put(pb2.SignalMessage(close=pb2.CloseSessionRequest()))
            await asyncio.sleep(0.2)
            signaling_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await signaling_task
        finally:
            stop_event.set()
            await outgoing.put(None)
            if preview_task is not None:
                preview_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await preview_task
            await pc.close()
            cv2.destroyAllWindows()


async def preview_remote_track(
    track,
    stop_event: asyncio.Event,
    window_name: str,
    duration: float,
) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    started = time.monotonic()
    while not stop_event.is_set():
        try:
            frame = await asyncio.wait_for(track.recv(), timeout=5.0)
        except (asyncio.TimeoutError, MediaStreamError):
            break

        image = frame.to_ndarray(format="bgr24")
        elapsed = time.monotonic() - started
        cv2.putText(
            image,
            "Press q to quit",
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            f"preview elapsed={elapsed:0.1f}s",
            (18, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window_name, image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            stop_event.set()
            break
        if duration > 0 and elapsed >= duration:
            stop_event.set()
            break
    cv2.destroyWindow(window_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preview remote WebRTC video via gRPC signaling.proto",
    )
    parser.add_argument("--host", default="192.168.1.26")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Stop preview after N seconds. Use 0 for manual close via q.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(
        preview_client(
            signaling_address=f"{args.host}:{args.port}",
            duration=args.duration,
        )
    )


if __name__ == "__main__":
    main()
