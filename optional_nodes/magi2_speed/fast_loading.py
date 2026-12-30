"""Loads MAGI-2's layers so that the SSD and the card work at the same time.

MAGI-2 keeps the first layers in memory and reads the last ones from the SSD in every step. The SSD then has little
to do in the first part of a step, and the card waits for it in the rest. Here the kept layers are spread between
the others, and a thread reads several heads ahead into RAM while the card computes the kept ones.

Only the order of loading changes. The weights and the calculation are MAGI-2's own.
"""

from __future__ import annotations

import contextlib
import importlib
import queue
import threading
import time

TAG = "[VRGDG MAGI2 Speed]"
KEY = "vrgdg_fast_loading"
GB = 1024**3
FORMATS = ("qtip_tcq_2bit", "qtip_tcq_15bit", "asym_w4a8_int8")


def spread(count: int, total: int) -> set[int]:
    """``count`` places out of ``total``, as evenly as possible."""
    count = max(0, min(count, total))
    return {int((i + 0.5) * total / count) for i in range(count)} if count else set()


def plan_layers(layers: list[int], on_card: int, in_ram: int) -> dict[int, str]:
    """Which layers stay on the card or in RAM. The rest is read from the SSD, evenly spread between them."""
    on_card = min(on_card, len(layers))
    in_ram = min(in_ram, len(layers) - on_card)
    from_disk = spread(len(layers) - on_card - in_ram, len(layers))
    kept = [layer for i, layer in enumerate(layers) if i not in from_disk]
    card = spread(on_card, len(kept))
    return {layer: "card" if i in card else "ram" for i, layer in enumerate(kept)}


class ReadAhead:
    """One thread that reads tasks in order into ``count`` sets of buffers."""

    def __init__(self, read, new_buffers, count: int) -> None:
        self._read, self._new = read, new_buffers
        self.count = max(1, int(count))
        self._sets: list[dict] | None = None
        self._thread: threading.Thread | None = None
        self.waited = 0.0

    def start(self, tasks: list) -> None:
        self.stop()
        self.waited = 0.0
        if not tasks:
            return
        if self._sets is None:
            self._sets = [self._new() for _ in range(self.count)]
        self._stop = threading.Event()
        self._free: queue.Queue = queue.Queue()
        self._ready: queue.Queue = queue.Queue()
        for buffers in self._sets:
            self._free.put(buffers)
        self._thread = threading.Thread(target=self._run, args=(list(tasks),), name="vrgdg-magi2-read", daemon=True)
        self._thread.start()

    def _run(self, tasks: list) -> None:
        try:
            for task in tasks:
                buffers = self._free.get()
                if buffers is None or self._stop.is_set():
                    return
                self._ready.put((task, buffers, self._read(task, buffers)))
        except BaseException as exc:  # handed to the thread that waits for it
            self._ready.put((None, None, exc))

    @property
    def active(self) -> bool:
        return self._thread is not None

    def take(self, task, buffers: dict) -> dict:
        """The tensors of ``task``. Their memory changes places with ``buffers``, so nothing is copied."""
        t0 = time.perf_counter()
        got, mine, tensors = self._ready.get()
        self.waited += time.perf_counter() - t0
        if got != task:
            if isinstance(tensors, BaseException):
                raise tensors
            raise RuntimeError(f"{TAG} Weights arrived out of order: wanted {task}, got {got}")
        for name in tensors:
            buffers[name], mine[name] = mine[name], buffers[name]
        self._free.put(mine)
        return tensors

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._free.put(None)
        self._thread.join()
        self._ready.put((None, None, RuntimeError("stopped")))  # frees a thread that still waits in take()
        self._thread = None

    def close(self) -> None:
        self.stop()
        for buffers in self._sets or []:
            for buffer in buffers.values():
                buffer.release()
        self._sets = None


def make_wrapper(ops, read_ahead_gb: float):
    """MAGI-2's own layer loader with the spread cache and the read-ahead added."""
    heads_module = importlib.import_module(ops.HeadStream.__module__)

    class FastHeads(heads_module.HeadStream):
        ahead: ReadAhead | None = None
        in_ram: dict = {}

        def start(self, tasks) -> None:
            self.stop()
            if self.ahead is not None:
                self.ahead.start([task for task in tasks if task[0] not in self.in_ram])
            super().start(tasks)

        def stop(self) -> None:
            if self._thread is not None and self.ahead is not None:
                self.ahead.stop()
            super().stop()

        def close(self) -> None:
            super().close()
            if self.ahead is not None:
                self.ahead.close()

    class FastLoadingWrapper(ops.StreamingMagi2Wrapper):
        def __init__(self, *args, **kwargs) -> None:
            self._plan: dict[int, str] | None = None
            super().__init__(*args, **kwargs)
            if self._heads is None or not self.reader.has_direct_io or not self._plain_layout():
                self._plan = {}  # another kind of model file: everything stays MAGI-2's own way
                print(f"{TAG} Faster loading does not know this model layout or speed mode and stays off.", flush=True)
                return
            head = sum(b1 - b0 for b0, b1 in self._offsets(self._moe_indices[0])) / self._head_count()
            self._ahead_count = max(2, round(read_ahead_gb * GB / head))
            self._ahead_bytes = int(self._ahead_count * head)
            self._heads = FastHeads(self.device, self._copy_stream, self._describe_head, self._fill_head,
                                    slots=self._heads.count)
            self._heads.in_ram = self._layer_moe_ram
            self._heads.ahead = ReadAhead(
                lambda task, buffers: super(FastLoadingWrapper, self)._fill_head(task, buffers),
                lambda: {name: ops.AlignedPinnedBuffer() for name, _, _ in self._HEAD_TENSORS},
                self._ahead_count,
            )

        def _plain_layout(self) -> bool:
            for i in self._moe_indices:
                for bank in ("W_gate_up", "W_down"):
                    marker = self.reader.read_quant_marker(f"block.layers.{i}.mlp.moe_mlp.{bank}") or {}
                    if marker.get("format") not in FORMATS:
                        return False
            return bool(self._moe_indices)

        def _head_count(self) -> int:
            return self.model.block.layers[self._moe_indices[0]].mlp.moe_mlp.local_heads

        def _offsets(self, layer_idx: int) -> list:
            return [self.reader.tensor_info(f"block.layers.{layer_idx}.mlp.moe_mlp.{bank}.{part}")["data_offsets"]
                    for _, bank, part in self._HEAD_TENSORS]

        def _make_plan(self) -> dict[int, str]:
            """In the first step, once MAGI-2 has settled how much memory it may use."""
            self.ram_cache_bytes = max(0, self.ram_cache_bytes - self._ahead_bytes)
            size = sum(b1 - b0 for b0, b1 in self._offsets(self._moe_indices[0])) + 65536  # and its codebooks
            dense = sum(
                b1 - b0 for i in self._dense_indices for key in self._layer_keys.get(i, ())
                for b0, b1 in [self.reader.tensor_info(key)["data_offsets"]]
            )
            plan = plan_layers(self._moe_indices, int(self.vram_cache_bytes // size),
                               int(max(0, self.ram_cache_bytes - dense) // size))
            places = list(plan.values())
            print(f"{TAG} Faster loading: {places.count('card')} layers stay on the card, {places.count('ram')} in RAM, "
                  f"{len(self._moe_indices) - len(plan)} come from the SSD, read {self._ahead_bytes / GB:.1f} GB ahead.",
                  flush=True)
            return plan

        @contextlib.contextmanager
        def _budget_for(self, layer_idx: int):
            """MAGI-2 fills its caches first come, first served: show it only the place planned for this layer."""
            saved = self.vram_cache_bytes, self.ram_cache_bytes
            place = self._plan.get(layer_idx)
            self.vram_cache_bytes = saved[0] if place == "card" else 0
            self.ram_cache_bytes = saved[1] if place == "ram" else 0
            try:
                yield
            finally:
                self.vram_cache_bytes, self.ram_cache_bytes = saved

        def _get_layer_moe_source(self, layer_idx, gu_prefix, dn_prefix):
            if self._plan is None:
                self._plan = self._make_plan()
            if not self._plan or self._first_step_done:
                return super()._get_layer_moe_source(layer_idx, gu_prefix, dn_prefix)
            with self._budget_for(layer_idx):
                return super()._get_layer_moe_source(layer_idx, gu_prefix, dn_prefix)

        def _prefetch_next_head0(self, next_idx, num_experts):
            if not self._plan or self._first_step_done:
                return super()._prefetch_next_head0(next_idx, num_experts)
            if next_idx not in self._plan:
                with self._budget_for(next_idx):
                    super()._prefetch_next_head0(next_idx, num_experts)

        def _fill_head(self, task, buffers):
            ahead = getattr(self._heads, "ahead", None)
            if ahead is not None and ahead.active and task[0] not in self._layer_moe_ram:
                return ahead.take(task, buffers)
            return super()._fill_head(task, buffers)

    return FastLoadingWrapper


_lock = threading.Lock()


def install(package: str) -> None:
    """Let MAGI-2's sampler use the faster loader, only for a model that came through the node."""
    pipeline = importlib.import_module(f"{package}.backend.pipeline")
    ops = importlib.import_module(f"{package}.backend.w4a8_ops")
    if getattr(pipeline.sample_latents, KEY, False):
        return
    original = pipeline.sample_latents

    def sample_latents(model_bundle, *args, **kwargs):
        ahead_gb = model_bundle.get(KEY)
        if not ahead_gb:
            return original(model_bundle, *args, **kwargs)
        with _lock:
            own = pipeline.StreamingMagi2Wrapper
            pipeline.StreamingMagi2Wrapper = make_wrapper(ops, float(ahead_gb))
            try:
                return original(model_bundle, *args, **kwargs)
            finally:
                pipeline.StreamingMagi2Wrapper = own

    setattr(sample_latents, KEY, True)
    pipeline.sample_latents = sample_latents
