# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NCCL-EP Groups and shared routing Handles for PyTorch tensors."""

from __future__ import annotations

import ctypes
import json
import os
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm.distributed.utils import all_reduce_int
from vllm.logger import init_logger

if TYPE_CHECKING:
    from nccl.core import Communicator  # type: ignore[import-not-found]
    from nccl.ep import Group as NativeGroup  # type: ignore[import-not-found]
    from nccl.ep import Handle as NativeHandle  # type: ignore[import-not-found]

    from vllm.config.nccl_ep import Algorithm, Layout, NcclEPGroupConfig
    from vllm.distributed.utils import StatelessProcessGroup

    from .pynccl import PyNcclCommunicator

logger = init_logger(__name__)

_GroupKey = tuple[str, str, int, int, int, int]
_HandleKey = tuple[_GroupKey, int, int]


def _ll_rdma_buffer_bytes(
    *,
    max_tokens_per_rank: int,
    token_bytes: int,
    num_ranks: int,
    num_experts: int,
    num_topk: int,
    layout: Layout,
) -> int:
    """Bytes an LL Group's RDMA buffer needs for one handle layout.

    Elastic Groups need their LL communication buffer, which NCCL-EP calls the
    RDMA buffer, sized once for every slot: its address must not change across
    resizes. Within one LSA team peers reach it over NVLink, and other teams
    over GIN. This only computes the size; NCCL-EP allocates it with the Group.
    The size mirrors NCCL-EP's `LowLatencyLayout` and `lamport_region_shape`
    until NCCL-EP exposes it.
    """

    def align(size: int, alignment: int) -> int:
        return -(-size // alignment) * alignment

    # Dispatch sends the rank-major header (8 bytes per top-k entry) for
    # either layout; combine slots hold 2-byte elements and their metadata.
    dispatch_msg = align(4 + 8 * num_topk, 16) + token_bytes
    hidden = token_bytes // 2
    combine_msg = align(2 * hidden + hidden // 128 * 4, 16)
    combine_send_slots = num_ranks if layout == "rank_major" else num_experts
    payload = max(
        (1 + num_ranks) * max_tokens_per_rank * dispatch_msg,
        (combine_send_slots + num_topk) * max_tokens_per_rank * combine_msg,
    )
    signals = align(4 * (num_experts + 2 * num_ranks), 128)
    size = 2 * (payload + signals)
    if os.environ.get("NCCL_EP_COMBINE_LSA", "").lower() == "lamport":
        segment = align(max_tokens_per_rank * combine_msg * num_topk, 256)
        size += align(4 * num_ranks, 256) + 2 * segment + 255
    return align(size, 128)


def _one_lsa_team(comm: Communicator) -> bool:
    # n_lsa_teams fails when libnccl is older than nccl4py's bindings.
    return comm.team_lsa.n_ranks == comm.nranks


@dataclass(frozen=True)
class NcclEPGroup:
    """A shared native Group and the layout and capacities it serves."""

    native_group: NativeGroup
    algorithm: Algorithm
    layout: Layout
    max_tokens_per_rank: int
    recv_capacity: int
    # An elastic Group's buffer is sized at creation for at most this top-k.
    max_num_topk: int | None = None

    @property
    def combine_applies_router_weights(self) -> bool:
        return self.algorithm == "ll" and self.layout == "expert_major"

    def init_handle(self, num_topk: int) -> NcclEPHandle:
        """Create a routing Handle for this Group's receive layout."""
        from nccl import ep as nccl_ep  # type: ignore[import-not-found]

        layout = getattr(nccl_ep.Layout, self.layout.upper())
        config = (
            nccl_ep.HandleConfig(dispatch_output_per_expert_alignment=1)
            if (self.algorithm, self.layout) == ("ht", "expert_major")
            else None
        )
        handle = self.native_group.init_handle(layout, config=config, num_topk=num_topk)
        return NcclEPHandle(self, handle)


@dataclass(frozen=True)
class NcclEPHandles:
    prefill: tuple[NcclEPHandle, ...]
    decode: tuple[NcclEPHandle, ...] = ()
    # Local weight index of each Group slot's expert, -1 for other ranks' slots.
    expert_map: torch.Tensor | None = None


class NcclEPHandle:
    """Bind routes and launch dispatch and combine on one native Handle."""

    def __init__(self, group: NcclEPGroup, handle: NativeHandle) -> None:
        self.group = group
        self._handle = handle
        self._device: torch.device | None = None
        self._routing: torch.Tensor | None = None  # unref: ignore[unused-attribute]
        # Keep the LL dispatch or combine descriptors alive until complete()
        # launches the receive phase.
        self._pending_descriptors: tuple[  # unref: ignore[unused-attribute]
            object, ...
        ] = ()
        self._pending_stream: torch.cuda.Stream | None = None
        self._done: torch.cuda.Event | None = None
        self._done_stream: torch.cuda.Stream | None = None
        self._in_flight = False

    @property
    def device(self) -> torch.device | None:
        return self._device

    @property
    def in_flight(self) -> bool:
        return self._in_flight

    def dispatch(
        self,
        routing: torch.Tensor,
        tokens: torch.Tensor,
        *,
        topk_weights: torch.Tensor,
        scales: torch.Tensor | None,
        recv_tokens: torch.Tensor,
        recv_weights: torch.Tensor | None,
        recv_ids: torch.Tensor | None,
        recv_scales: torch.Tensor | None,
        recv_counts: torch.Tensor | None,
        recv_offsets: torch.Tensor | None,
        recv_total: torch.Tensor | None,
        use_native_fp8: bool,
        round_scales: bool,
        staged: bool,
        stream: torch.cuda.Stream,
        capturing: bool = False,
    ) -> None:
        from nccl import ep as nccl_ep  # type: ignore[import-not-found]

        if self._in_flight:
            raise RuntimeError("NCCL EP dispatch has an unfinished invocation.")
        if not capturing and self._done is not None and stream != self._done_stream:
            stream.wait_event(self._done)

        tensor = nccl_ep.Tensor
        combine_applies_router_weights = self.group.combine_applies_router_weights
        inputs = nccl_ep.DispatchInputs(
            tokens=tensor(tokens),
            topk_weights=None
            if combine_applies_router_weights
            else tensor(topk_weights),
            scales=tensor(scales) if scales is not None else None,
        )
        outputs = nccl_ep.DispatchOutputs(
            tokens=tensor(recv_tokens),
            topk_weights=tensor(recv_weights) if recv_weights is not None else None,
            topk_idx=tensor(recv_ids) if recv_ids is not None else None,
            scales=tensor(recv_scales) if recv_scales is not None else None,
        )
        expert_counts = tensor(recv_counts) if recv_counts is not None else None
        handle_layout = None
        if self.group.algorithm == "ht":
            assert recv_total is not None
            handle_layout = nccl_ep.LayoutInfo(
                expert_counters=expert_counts,
                expert_offsets=tensor(recv_offsets)
                if recv_offsets is not None
                else None,
                recv_total_counter=tensor(recv_total),
            )
        dispatch_layout = nccl_ep.LayoutInfo(
            expert_counters=expert_counts if combine_applies_router_weights else None,
            recv_topk_idx_kind=nccl_ep.ExpertIdKind.GLOBAL,
        )

        if use_native_fp8:
            recipe = nccl_ep.DispatchQuantizationRecipe.DS_FP8E3M4
        elif scales is not None:
            recipe = nccl_ep.DispatchQuantizationRecipe.FWD
        else:
            recipe = nccl_ep.DispatchQuantizationRecipe.NONE
        self._device = tokens.device
        self._handle.update(
            tensor(routing), layout_info=handle_layout, stream=stream.cuda_stream
        )
        # The Handle keeps the routing tensor's address until the following update.
        self._routing = routing
        self._handle.dispatch(
            inputs,
            outputs,
            layout_info=dispatch_layout,
            config=nccl_ep.DispatchConfig(
                send_only=int(staged),
                quantization_recipe=recipe,
                round_scales=int(round_scales),
            ),
            stream=stream.cuda_stream,
        )
        self._in_flight = True
        if staged:
            self._pending_descriptors = (inputs, outputs, dispatch_layout)
            self._pending_stream = stream

    def combine(
        self,
        expert_output: torch.Tensor,
        output: torch.Tensor,
        *,
        weights: torch.Tensor | None,
        staged: bool,
        stream: torch.cuda.Stream,
    ) -> None:
        from nccl import ep as nccl_ep  # type: ignore[import-not-found]

        inputs = nccl_ep.CombineInputs(tokens=nccl_ep.Tensor(expert_output))
        outputs = nccl_ep.CombineOutputs(
            tokens=nccl_ep.Tensor(output),
            topk_weights=nccl_ep.Tensor(weights) if weights is not None else None,
        )
        self._handle.combine(
            inputs,
            outputs,
            config=nccl_ep.CombineConfig(send_only=int(staged)),
            stream=stream.cuda_stream,
        )
        if staged:
            self._pending_descriptors = (inputs, outputs)
            self._pending_stream = stream

    def complete(self) -> None:
        if self._pending_stream is not None:
            self._handle.complete(stream=self._pending_stream.cuda_stream)
            self._pending_stream = None
            self._pending_descriptors = ()

    def complete_combine(
        self,
        stream: torch.cuda.Stream,
        *,
        capturing: bool,
        done_event: torch.cuda.Event | None = None,
    ) -> None:
        self.complete()
        if not capturing:
            if done_event is not None:
                self._done = done_event
            else:
                if self._done is None:
                    self._done = torch.cuda.Event()
                self._done.record(stream)
            self._done_stream = stream
        self._in_flight = False

    def destroy(self) -> None:
        self._handle.destroy()
        self._routing = None
        self._device = None
        self._done = None
        self._done_stream = None
        self._in_flight = False


class NcclEPGroupCache:
    """Own the native Groups and routing Handles for one EP process group."""

    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        tcp_store_group: StatelessProcessGroup | None,
        *,
        pynccl_comm: PyNcclCommunicator | None,
        max_num_ranks: int | None = None,
        joining: bool = False,
    ) -> None:
        """Set `max_num_ranks` for elastic Groups; `joining` for a new rank."""
        self._cpu_group = cpu_group
        self._tcp_store_group = tcp_store_group
        self._rank = cpu_group.rank()
        self._world_size = cpu_group.size()
        self._pynccl_comm = pynccl_comm
        self._max_num_ranks = max_num_ranks
        self._joining = joining
        self._comm: Communicator | None = None
        self._next_comm: Communicator | None = None
        self._owns_comm = True
        self._groups: dict[_GroupKey, NcclEPGroup] = {}
        self._handles: dict[_HandleKey, NcclEPHandle] = {}
        self._expert_maps: dict[int, torch.Tensor] = {}
        self._crosses_transport_class = False

    @property
    def comm(self) -> Communicator | None:
        return self._comm

    @property
    def crosses_transport_class(self) -> bool:
        """Whether the staged or last resize moved between one LSA team and several.

        The dispatch and combine kernels then change, so surviving ranks must
        recapture CUDA graphs after `finish_resize`, and every rank must wait
        for that before serving. Joining ranks keep their warmup graphs.
        """
        return self._crosses_transport_class

    @property
    def num_ranks(self) -> int:
        """Ranks the Groups are sized for: every slot of elastic Groups."""
        return self._max_num_ranks or self._world_size

    def _get_pynccl_comm_ptr(self) -> int | None:
        from nccl import core as nccl_core  # type: ignore[import-not-found]

        pynccl_comm = self._pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            return None
        libnccl = nccl_core.get_version().libnccl
        if libnccl is None or libnccl.path is None:
            return None
        try:
            lib = ctypes.CDLL(libnccl.path, mode=os.RTLD_NOLOAD)
        except OSError:
            return None
        if lib._handle != pynccl_comm.nccl.lib._handle:
            return None
        return pynccl_comm.comm.value

    def _init_elastic_communicator(
        self, cpu_group: dist.ProcessGroup, store_group: StatelessProcessGroup | None
    ) -> Communicator:
        """Create an NCCL-EP-owned communicator over an elastic EP group.

        Rank 0 always stays across a resize and also says whether the current
        communicator is one LSA team, so every rank, joining ranks included,
        learns whether the resize changes the transport class.
        """
        from nccl import core as nccl_core  # type: ignore[import-not-found]

        assert store_group is not None, "Elastic EP groups are stateless."
        rank, key = cpu_group.rank(), "nccl_ep/communicator"
        if rank == 0:
            one_team = None if self._comm is None else _one_lsa_team(self._comm)
            unique_id = bytes(nccl_core.get_unique_id()).hex()
            store_group.store.set(key, json.dumps([unique_id, one_team]))
        unique_id, one_team = json.loads(store_group.store.get(key))
        comm = nccl_core.Communicator.init(
            nranks=cpu_group.size(),
            rank=rank,
            unique_id=nccl_core.UniqueId.from_bytes(bytes.fromhex(unique_id)),
        )
        self._crosses_transport_class = (
            one_team is not None and one_team != _one_lsa_team(comm)
        )
        return comm

    def _init_communicator(self) -> Communicator:
        from nccl import core as nccl_core  # type: ignore[import-not-found]

        if self._max_num_ranks is not None:
            return self._init_elastic_communicator(
                self._cpu_group, self._tcp_store_group
            )
        ptr = self._get_pynccl_comm_ptr()
        # Every rank must use the same communicator for collective group creation.
        if self._tcp_store_group is not None:
            borrow = all(self._tcp_store_group.all_gather_obj(ptr is not None))
        else:
            borrow = bool(all_reduce_int(self._cpu_group, int(ptr is not None)))
        if borrow:
            assert ptr is not None
            comm = nccl_core.Communicator(ptr=ptr)
            self._owns_comm = False
            logger.debug("NCCL-EP is reusing the EP group's PyNccl communicator.")
            return comm

        rank = self._cpu_group.rank()
        unique_id = nccl_core.get_unique_id() if rank == 0 else None
        if self._tcp_store_group is not None:
            unique_id = self._tcp_store_group.broadcast_obj(unique_id, src=0)
        else:
            values = [unique_id]
            dist.broadcast_object_list(values, group=self._cpu_group, group_src=0)
            unique_id = values[0]
        if unique_id is None:
            raise RuntimeError("NCCL-EP bootstrap did not receive a unique ID.")
        return nccl_core.Communicator.init(
            nranks=self._world_size, rank=rank, unique_id=unique_id
        )

    def _get_or_create_group(
        self,
        config: NcclEPGroupConfig,
        num_local_experts: int,
        num_topk: int,
        token_bytes: int,
    ) -> tuple[_GroupKey, NcclEPGroup]:
        """Look up one phase Group while the manager lock is held."""
        from nccl import ep as nccl_ep  # type: ignore[import-not-found]

        algorithm, layout = config.algorithm, config.layout
        max_tokens_per_rank = config.max_tokens_per_rank
        assert algorithm is not None and layout is not None
        assert isinstance(max_tokens_per_rank, int)
        if max_tokens_per_rank <= 0:
            raise ValueError("NCCL-EP requires a positive dispatch token capacity.")

        # An elastic Group spans every slot, each with this rank's expert count.
        num_ranks = self.num_ranks
        num_experts = num_local_experts * num_ranks
        recv_capacity = num_ranks * max_tokens_per_rank
        if (algorithm, layout) == ("ht", "expert_major"):
            # HT/EM uses one receive row per local expert hit by a token.
            recv_capacity *= min(num_topk, num_experts // num_ranks)

        key = (
            algorithm,
            layout,
            num_experts,
            max_tokens_per_rank,
            recv_capacity,
            token_bytes,
        )
        if key not in self._groups:
            if self._comm is None:
                self._comm = self._init_communicator()
            rdma_buffer_size = (
                None
                if self._max_num_ranks is None
                else _ll_rdma_buffer_bytes(
                    max_tokens_per_rank=max_tokens_per_rank,
                    token_bytes=token_bytes,
                    num_ranks=num_ranks,
                    num_experts=num_experts,
                    num_topk=num_topk,
                    layout=layout,
                )
            )
            if rdma_buffer_size is not None:
                logger.info_once(
                    "Elastic NCCL-EP %s Group: %.1f MiB LL buffer for %d ranks, "
                    "%d tokens per rank",
                    layout,
                    rdma_buffer_size / 2**20,
                    num_ranks,
                    max_tokens_per_rank,
                )
            elastic = (
                {}
                if rdma_buffer_size is None
                else dict(
                    elasticity_mode=nccl_ep.ElasticityMode.ON,
                    max_num_ranks=num_ranks,
                    enable_mask=True,
                    num_topk=num_topk,
                    rdma_buffer_size=rdma_buffer_size,
                )
            )
            native_config = nccl_ep.GroupConfig(
                algorithm=(
                    nccl_ep.Algorithm.HIGH_THROUGHPUT
                    if algorithm == "ht"
                    else nccl_ep.Algorithm.LOW_LATENCY
                ),
                num_experts=num_experts,
                max_dispatch_tokens_per_rank=max_tokens_per_rank,
                max_recv_tokens_per_rank=recv_capacity if algorithm == "ht" else 0,
                max_token_bytes=token_bytes,
                **elastic,
            )
            # A joining rank's Groups pair with the survivors' prepare_resize.
            create = nccl_ep.Group.join if self._joining else nccl_ep.Group.create
            self._groups[key] = NcclEPGroup(
                native_group=create(self._comm, native_config),
                algorithm=algorithm,
                layout=layout,
                max_tokens_per_rank=max_tokens_per_rank,
                recv_capacity=recv_capacity,
                max_num_topk=None if rdma_buffer_size is None else num_topk,
            )
        group = self._groups[key]
        if group.max_num_topk is not None and num_topk > group.max_num_topk:
            raise ValueError(
                f"An elastic NCCL-EP Group sized for top-k {group.max_num_topk} "
                f"cannot serve top-k {num_topk}."
            )
        return key, group

    def get_or_create(
        self,
        *,
        prefill: NcclEPGroupConfig,
        decode: NcclEPGroupConfig | None,
        num_experts: int,
        num_topk: int,
        token_bytes: int,
        num_ubatches: int = 1,
        ep_size: int | None = None,
    ) -> NcclEPHandles:
        """Look up shared phase Groups and Handles in collective order.

        `num_experts` is the expert count of `ep_size` EP ranks, by default this
        cache's. While a resize is staged, the next EP group asks for its own.
        """
        ep_size = ep_size or self._world_size
        if num_experts <= 0 or num_experts % ep_size:
            raise ValueError(
                f"NCCL-EP requires a positive number of experts split evenly over "
                f"{ep_size} EP ranks, got {num_experts}."
            )
        num_local_experts = num_experts // ep_size
        if num_topk <= 0:
            raise ValueError("NCCL-EP requires a positive top-k count.")
        if token_bytes <= 0 or token_bytes % 16:
            raise ValueError("NCCL-EP requires token bytes to be a multiple of 16.")
        if num_ubatches <= 0:
            raise ValueError("NCCL-EP requires a positive microbatch count.")
        if decode is not None:
            prefill_cap = prefill.max_tokens_per_rank
            decode_cap = decode.max_tokens_per_rank
            assert isinstance(prefill_cap, int) and isinstance(decode_cap, int)
            if not (0 < decode_cap < prefill_cap):
                raise ValueError(
                    "NCCL-EP decode Group requires a positive per-rank capacity "
                    "smaller than the prefill capacity."
                )

        prefill_entry = self._get_or_create_group(
            prefill, num_local_experts, num_topk, token_bytes
        )
        decode_entry = (
            self._get_or_create_group(decode, num_local_experts, num_topk, token_bytes)
            if decode is not None
            else None
        )

        # Handle creation may grow group buffers referenced by CUDA graphs.
        # Reuse handles per (Group, num_topk, ubatch) across layers and reloads.
        created: dict[_HandleKey, NcclEPHandle] = {}
        with ExitStack() as cleanup:

            def get_phase_handles(
                group_key: _GroupKey, group: NcclEPGroup
            ) -> tuple[NcclEPHandle, ...]:
                handles = []
                for ubatch_id in range(num_ubatches):
                    handle_key = (group_key, num_topk, ubatch_id)
                    handle = self._handles.get(handle_key) or created.get(handle_key)
                    if handle is None:
                        handle = group.init_handle(num_topk)
                        cleanup.callback(handle.destroy)
                        created[handle_key] = handle
                    handles.append(handle)
                return tuple(handles)

            prefill_handles = get_phase_handles(*prefill_entry)
            decode_handles = (
                get_phase_handles(*decode_entry) if decode_entry is not None else ()
            )
            self._handles.update(created)
            cleanup.pop_all()

        return NcclEPHandles(
            prefill=prefill_handles,
            decode=decode_handles,
            expert_map=self._get_expert_map(num_local_experts),
        )

    def _get_expert_map(self, num_local_experts: int) -> torch.Tensor:
        # Shared like the Handles, so CUDA graphs that read it outlive adapter
        # rebuilds and the layer's own map, which elastic EP reallocates.
        expert_map = self._expert_maps.get(num_local_experts)
        if expert_map is None:
            local = torch.arange(
                self.num_ranks * num_local_experts,
                dtype=torch.int32,
                device=torch.accelerator.current_accelerator(),
            )
            local -= self._rank * num_local_experts
            expert_map = torch.where(
                (local >= 0) & (local < num_local_experts), local, -1
            )
            self._expert_maps[num_local_experts] = expert_map
        return expert_map

    def prepare_resize(
        self, cpu_group: dist.ProcessGroup, store_group: StatelessProcessGroup | None
    ) -> Communicator:
        """Set up every Group on the next EP group while serving continues."""
        assert self._comm is not None and self._next_comm is None
        self._next_comm = self._init_elastic_communicator(cpu_group, store_group)
        for group in self._groups.values():
            group.native_group.prepare_resize(self._next_comm)
        return self._next_comm

    def finish_resize(self) -> None:
        """Switch every Group to the prepared EP group, or admit a joining rank."""
        stream = self._drain()
        for group in self._groups.values():
            group.native_group.finish_resize(stream=stream)
        if self._next_comm is not None:
            self._comm, self._next_comm = self._next_comm, None
            self._world_size = self._comm.nranks
        self._joining = False

    def leave(self) -> None:
        """Retire every Group on a rank that the next EP group excludes."""
        stream = self._drain()
        for group in self._groups.values():
            group.native_group.leave(stream=stream)

    def _drain(self) -> int:
        # The switch requires every operation on the Groups to have finished.
        for handle in self._handles.values():
            handle.complete()
        torch.accelerator.synchronize()
        return torch.cuda.current_stream().cuda_stream

    def max_sms_used(self) -> int | None:
        # LL runs DBO on the compute stream; HT overlaps on the comm stream.
        if self._groups and all(
            group.algorithm == "ll" for group in self._groups.values()
        ):
            return 0
        return None

    def destroy(self) -> None:
        handles = tuple(self._handles.values())
        for handle in reversed(handles):
            handle.complete()
        devices = {handle.device for handle in handles if handle.device is not None}
        for device in devices:
            # Graph replay can enqueue work without entering the adapter.
            torch.accelerator.synchronize(device)
        for handle in reversed(handles):
            handle.destroy()
        self._handles.clear()
        for group in reversed(self._groups.values()):
            group.native_group.destroy()
        self._groups.clear()
        self._expert_maps.clear()
        if self._next_comm is not None:
            # A staged resize that never finished.
            self._next_comm.destroy()
        self._next_comm = None
        if self._comm is not None and self._owns_comm:
            self._comm.destroy()
        self._comm = None
