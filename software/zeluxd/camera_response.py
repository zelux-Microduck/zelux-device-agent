"""Own camera teardown outside Starlette's cancellable streaming task scope."""
import anyio
from fastapi.responses import StreamingResponse


class CameraStreamingResponse(StreamingResponse):
    def __init__(self, content, frames, camera, **kwargs):
        super().__init__(content, **kwargs)
        self.frames = frames
        self.camera = camera

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # A disconnect can happen during send(), with the generator suspended
            # at yield. Closing only inside its body does not cover that case.
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    try:
                        await self.frames.aclose()
                    finally:
                        wait = getattr(self.camera, 'wait_preview_closed', None)
                        if wait:
                            await wait()
