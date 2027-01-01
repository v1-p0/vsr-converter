# ABOUTME: Turns interlaced frames into full pictures with the FFmpeg filter bwdif.
# ABOUTME: Runs on the CPU, because the FFmpeg inside PyAV has no deinterlacer for the GPU.
from fractions import Fraction
from typing import Any

from av.error import BlockingIOError, EOFError
from av.filter import Graph
from av.video.frame import VideoFrame

FILTER_MODES = {"double": "send_field", "single": "send_frame"}


class Deinterlacer:
    """Makes one picture from each field ("double") or from each frame ("single")."""

    def __init__(self, mode: str, time_base: Fraction) -> None:
        self._mode, self._time_base = mode, time_base
        self._graph: Graph | None = None

    def push(self, frame: VideoFrame) -> list[VideoFrame]:
        """Add one frame and return the pictures that are ready. The filter also looks at the next frame."""
        if self._graph is None:
            self._graph = self._make_graph(frame)
        self._graph.push(frame)
        return self._pull(self._graph)

    def finish(self) -> list[VideoFrame]:
        if self._graph is None:
            return []
        self._graph.push(None)
        return self._pull(self._graph)

    def _make_graph(self, frame: VideoFrame) -> Graph:
        graph = Graph()
        size: dict[str, Any] = {"width": frame.width, "height": frame.height, "format": frame.format}
        source = graph.add_buffer(**size, time_base=self._time_base)
        # Frames that are marked as progressive pass through without a change.
        bwdif = graph.add("bwdif", f"mode={FILTER_MODES[self._mode]}:deint=interlaced")
        graph.link_nodes(source, bwdif, graph.add("buffersink")).configure()
        return graph

    def _pull(self, graph: Graph) -> list[VideoFrame]:
        pictures: list[VideoFrame] = []
        while True:
            try:
                pictures.append(graph.vpull())
            except BlockingIOError, EOFError:
                return pictures
