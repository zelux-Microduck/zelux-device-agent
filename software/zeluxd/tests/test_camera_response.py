import asyncio
from types import SimpleNamespace
import unittest

import anyio

from zeluxd.camera_response import CameraStreamingResponse
from zeluxd.hal.radxa import RadxaHal
from zeluxd.modules.vision import Module


class CameraResponseTests(unittest.TestCase):
    def test_disconnect_closes_frames_even_when_suspended_during_send(self):
        async def check():
            sent = anyio.Event()
            closed = []

            async def frames():
                try:
                    yield b'jpeg'
                    await anyio.sleep_forever()
                finally:
                    await anyio.sleep(0.001)
                    closed.append('frames')

            async def wait_closed():
                await anyio.sleep(0.001)
                closed.append('reaped')

            hal = RadxaHal.__new__(RadxaHal)
            hal.camera = SimpleNamespace(preview_frames=frames, wait_preview_closed=wait_closed)
            vision = Module.__new__(Module)
            vision.hal = hal
            stream = vision.preview_frames()
            first = await anext(stream)
            self.assertTrue(vision._captured_frame)
            self.assertEqual(vision._cam_err, "")
            async def body():
                yield first
                await anyio.sleep_forever()

            async def receive():
                await sent.wait()
                return {'type': 'http.disconnect'}

            async def send(message):
                if message['type'] == 'http.response.body':
                    sent.set()
                    await anyio.sleep_forever()

            response = CameraStreamingResponse(body(), stream)
            await response({'type': 'http', 'asgi': {'spec_version': '2.3'}}, receive, send)
            self.assertEqual(closed, ['frames', 'reaped'])
        asyncio.run(check())

    def test_failed_send_before_body_closes_already_primed_camera(self):
        async def check():
            closed = []
            async def frames():
                try:
                    yield b'jpeg'
                finally:
                    closed.append('frames')
            stream = frames()
            await anext(stream)
            async def body():
                yield b'jpeg'
            async def send(message):
                raise OSError('connection lost')
            response = CameraStreamingResponse(body(), stream)
            with self.assertRaises(Exception):
                await response({'type': 'http', 'asgi': {'spec_version': '2.4'}}, None, send)
            self.assertEqual(closed, ['frames'])
        asyncio.run(check())

    def test_disconnect_while_reading_reaps_driver_outside_cancellation(self):
        async def check():
            reading = anyio.Event()
            closed = []
            async def frames():
                yield b'first'
                reading.set()
                await anyio.sleep_forever()
            async def wait_closed():
                await anyio.sleep(0.001)
                closed.append('reaped')
            hal = RadxaHal.__new__(RadxaHal)
            hal.camera = SimpleNamespace(preview_frames=frames, wait_preview_closed=wait_closed)
            vision = Module.__new__(Module)
            vision.hal = hal
            stream = vision.preview_frames()
            first = await anext(stream)
            async def body():
                yield first
                async for frame in stream:
                    yield frame
            async def receive():
                await reading.wait()
                return {'type': 'http.disconnect'}
            async def send(message):
                pass
            response = CameraStreamingResponse(body(), stream)
            await response({'type': 'http', 'asgi': {'spec_version': '2.3'}}, receive, send)
            self.assertEqual(closed, ['reaped'])
        asyncio.run(check())
