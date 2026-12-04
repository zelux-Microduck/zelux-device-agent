import asyncio
from types import SimpleNamespace
import unittest

import anyio

from zeluxd.camera_response import CameraStreamingResponse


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

            stream = frames()
            first = await anext(stream)
            async def body():
                yield first
                await anyio.sleep_forever()

            async def wait_closed():
                await anyio.sleep(0.001)
                closed.append('reaped')

            async def receive():
                await sent.wait()
                return {'type': 'http.disconnect'}

            async def send(message):
                if message['type'] == 'http.response.body':
                    sent.set()
                    await anyio.sleep_forever()

            response = CameraStreamingResponse(body(), stream,
                SimpleNamespace(wait_preview_closed=wait_closed))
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
            response = CameraStreamingResponse(body(), stream, SimpleNamespace())
            with self.assertRaises(Exception):
                await response({'type': 'http', 'asgi': {'spec_version': '2.4'}}, None, send)
            self.assertEqual(closed, ['frames'])
        asyncio.run(check())
