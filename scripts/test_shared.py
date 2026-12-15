"""Exercise the public runtime ABI using only opaque handles and Python's ctypes."""

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

FP32, PACKED, MMAP_STREAM, ROM = range(4)


class StaticRequirements(ct.Structure):
    _fields_ = [(name, ct.c_size_t) for name in (
        "tensor_count", "edge_count", "vector_floats", "state_floats",
        "scratch_floats", "compact_scratch_floats", "checkpoint_bytes",
        "input_floats", "output_floats",
    )]


class SessionSequence(ct.Structure):
    _fields_ = (
        ("state", ct.POINTER(ct.c_float)),
        ("state_dim", ct.c_size_t),
        ("obs", ct.POINTER(ct.c_float)),
        ("n_steps", ct.c_size_t),
        ("actions_out", ct.POINTER(ct.c_int)),
        ("logits_out", ct.POINTER(ct.c_float)),
    )


def bind_runtime(path):
    runtime = ct.CDLL(os.fspath(path.resolve()))
    handle = ct.c_void_p
    handle_out = ct.POINTER(handle)
    float_out = ct.POINTER(ct.c_float)
    int_out = ct.POINTER(ct.c_int)
    signatures = (
        ("pico_plan_buffer_static", ct.c_int, handle, ct.c_size_t, ct.c_int,
         ct.POINTER(StaticRequirements)),
        ("pico_plan_buffer_static_mode", ct.c_int, handle, ct.c_size_t, ct.c_int, ct.c_int,
         ct.POINTER(StaticRequirements)),
        ("pico_static_memory_bytes", ct.c_int, ct.POINTER(StaticRequirements),
         ct.c_size_t, ct.c_size_t, ct.c_int, ct.POINTER(ct.c_size_t)),
        ("pico_model_create_from_file", ct.c_int, ct.c_char_p, ct.c_int, ct.c_int, handle_out),
        ("pico_model_create_from_buffer", ct.c_int, handle, ct.c_size_t, ct.c_int, ct.c_int, handle_out),
        ("pico_model_destroy", None, handle),
        ("pico_model_in_dim", ct.c_uint32, handle),
        ("pico_model_out_dim", ct.c_uint32, handle),
        ("pico_model_weight_bytes", ct.c_size_t, handle),
        ("pico_model_state_dim", ct.c_size_t, handle),
        ("pico_model_scratch_floats", ct.c_size_t, handle),
        ("pico_model_compact_scratch_floats", ct.c_size_t, handle),
        (
            "pico_model_run_session_batch",
            ct.c_int, handle, float_out, ct.c_size_t, ct.POINTER(SessionSequence), ct.c_size_t,
        ),
        (
            "pico_model_run_session_batch_compact",
            ct.c_int, handle, float_out, ct.c_size_t, ct.POINTER(SessionSequence), ct.c_size_t,
        ),
        ("pico_agent_create", ct.c_int, handle, handle_out),
        ("pico_agent_create_compact", ct.c_int, handle, handle_out),
        ("pico_agent_destroy", None, handle),
        ("pico_agent_state_dim", ct.c_size_t, handle),
        ("pico_agent_state_bytes", ct.c_size_t, handle),
        ("pico_agent_run_sequence", ct.c_int, handle, float_out, ct.c_size_t, int_out, float_out),
        (
            "pico_agent_run_sequence_with_state",
            ct.c_int, handle, float_out, ct.c_size_t, float_out, ct.c_size_t, int_out, float_out,
        ),
        ("pico_agent_run_session_batch", ct.c_int, handle, ct.POINTER(SessionSequence), ct.c_size_t),
        ("pico_agent_checkpoint_size", ct.c_size_t, handle),
        ("pico_agent_export_checkpoint", ct.c_int, handle, handle, ct.c_size_t),
        ("pico_agent_import_checkpoint", ct.c_int, handle, handle, ct.c_size_t),
        (
            "pico_agent_export_state_checkpoint",
            ct.c_int, handle, float_out, ct.c_size_t, handle, ct.c_size_t,
        ),
        (
            "pico_agent_import_state_checkpoint",
            ct.c_int, handle, float_out, ct.c_size_t, handle, ct.c_size_t,
        ),
    )
    for name, result, *args in signatures:
        function = getattr(runtime, name)
        function.restype = result
        function.argtypes = args
    return runtime


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def test_failed_creation(runtime):
    model = ct.c_void_p(1)
    invalid = ct.create_string_buffer(b"bad model")
    status = runtime.pico_model_create_from_buffer(invalid, len(invalid) - 1, 0, 1, ct.byref(model))
    check(status == -3 and model.value is None, "invalid model buffer")
    model.value = 1
    status = runtime.pico_model_create_from_file(b"", 0, 1, ct.byref(model))
    check(status == -2 and model.value is None, "unreadable model file")
    for create in (runtime.pico_agent_create, runtime.pico_agent_create_compact):
        agent = ct.c_void_p(1)
        status = create(None, ct.byref(agent))
        check(status == -1 and agent.value is None, "agent creation without a model")
    check(runtime.pico_model_state_dim(None) == 0, "null model state dimension")
    check(runtime.pico_model_scratch_floats(None) == 0, "null model scratch size")
    check(runtime.pico_model_compact_scratch_floats(None) == 0, "null compact scratch size")
    check(runtime.pico_model_run_session_batch(None, None, 0, None, 0) == -1, "null model batch")
    check(runtime.pico_model_run_session_batch_compact(None, None, 0, None, 0) == -1,
          "null compact model batch")
    runtime.pico_agent_destroy(None)
    runtime.pico_model_destroy(None)


def sequence_buffers(rows, in_dim, out_dim):
    obs = (ct.c_float * (len(rows) * in_dim))(
        *(value for row in rows for value in row[:in_dim])
    )
    actions = (ct.c_int * len(rows))()
    logits = (ct.c_float * (len(rows) * out_dim))()
    return obs, actions, logits


def run_sequence(runtime, agent, rows, in_dim, out_dim, *, state=None):
    obs, actions, logits = sequence_buffers(rows, in_dim, out_dim)
    if state is None:
        status = runtime.pico_agent_run_sequence(agent, obs, len(rows), actions, logits)
    else:
        status = runtime.pico_agent_run_sequence_with_state(
            agent, state, len(state), obs, len(rows), actions, logits
        )
    check(status == 0, "sequence inference failed")
    return list(actions), logits


def test_session_batch(runtime, model, agent, reference, rows, run_batch, count):
    in_dim = runtime.pico_model_in_dim(model)
    out_dim = runtime.pico_model_out_dim(model)
    state_dim = runtime.pico_model_state_dim(model)
    vectors = (rows[:1], rows[1:])
    states = [(ct.c_float * state_dim)() for _ in vectors]
    buffers = [sequence_buffers(steps, in_dim, out_dim) for steps in vectors]
    jobs = (SessionSequence * len(vectors))(
        *(SessionSequence(state, state_dim, obs, len(actions), actions, logits)
          for state, (obs, actions, logits) in zip(states, buffers))
    )
    # Scratch need not start at zero. Leave a guard just beyond its capacity.
    scratch = (ct.c_float * (count + 1))(*([123.0] * (count + 1)))

    writable = [scratch, *states]
    for _, actions, logits in buffers:
        writable.extend((actions, logits))
    before = [bytes(buf) for buf in writable]
    check(run_batch(model, None, 0, None, 0) == 0, "empty model batch")
    check(run_batch(model, None, count, jobs, len(jobs)) == -1, "missing scratch")
    check(run_batch(model, scratch, count - 1, jobs, len(jobs)) == -1, "short scratch")
    check(run_batch(model, scratch, count, None, len(jobs)) == -1, "missing jobs")
    jobs[-1].state_dim = 0
    check(runtime.pico_agent_run_session_batch(agent, jobs, len(jobs)) == -1, "bad batch shape")
    check(run_batch(model, scratch, count, jobs, len(jobs)) == -1, "bad model batch shape")
    check([bytes(buf) for buf in writable] == before, "invalid batch modified scratch, state or outputs")
    jobs[-1].state_dim = state_dim
    # Continue the same sessions with caller-owned scratch and compare both
    # batches with independent per-session calls, including the final states.
    references = [(ct.c_float * state_dim)() for _ in vectors]
    for run, args in (
        (runtime.pico_agent_run_session_batch, (agent,)),
        (run_batch, (model, scratch, count)),
    ):
        check(run(*args, jobs, len(jobs)) == 0, "session batch")
        for steps, state, ref, (_, actions, logits) in zip(vectors, states, references, buffers):
            expected_actions, expected_logits = run_sequence(
                runtime, reference, steps, in_dim, out_dim, state=ref
            )
            check(list(actions) == expected_actions, "batch actions")
            check(bytes(logits) == bytes(expected_logits), "batch logits")
            check(bytes(state) == bytes(ref), "batch final state")
    check(scratch[-1] == 123.0, "model batch exceeded scratch capacity")


def test_model(runtime, model_path, trace_path, scratch_floats, compact_floats, mode,
               *, from_buffer=False, reference=None):
    model, agent = ct.c_void_p(), ct.c_void_p()
    try:
        if not from_buffer:
            status = runtime.pico_model_create_from_file(
                os.fsencode(model_path), mode, 1, ct.byref(model)
            )
        else:
            data = model_path.read_bytes()
            memory = ct.create_string_buffer(data, len(data))
            status = runtime.pico_model_create_from_buffer(
                memory, len(memory), mode, 1, ct.byref(model)
            )
            # Make any retained views into the original buffer fail deterministically.
            ct.memset(memory, 0, len(memory))
            del memory
        check(status == 0 and model.value, f"load {model_path} in mode {mode}")

        trace = trace_path.read_bytes()
        _, _, in_dim, out_dim = struct.unpack_from("<4sIII", trace)
        check(runtime.pico_model_in_dim(model) == in_dim, "model input dimension")
        check(runtime.pico_model_out_dim(model) == out_dim, "model output dimension")
        row = struct.Struct(f"<{in_dim + out_dim}fI")
        rows = [row.unpack_from(trace, 28 + n * row.size) for n in range(3)]

        check(runtime.pico_agent_create(model, ct.byref(agent)) == 0, "create agent")
        run_sequence(runtime, agent, rows[:1], in_dim, out_dim)
        size = runtime.pico_agent_checkpoint_size(agent)
        check(size > 0, "agent checkpoint size")
        checkpoint = ct.create_string_buffer(size)
        status = runtime.pico_agent_export_checkpoint(agent, checkpoint, size)
        check(status == 0, "export checkpoint")
        actions, logits = run_sequence(runtime, agent, rows[1:], in_dim, out_dim)
        check(actions == [step[-1] for step in rows[1:]], "reference action parity")
        expected = [value for step in rows[1:] for value in step[in_dim:-1]]
        check(all(abs(a - b) <= 1e-5 for a, b in zip(logits, expected)), "reference logit parity")

        state_dim = runtime.pico_agent_state_dim(agent)
        check(state_dim > 0, "agent state dimension")
        check(runtime.pico_model_state_dim(model) == state_dim, "model state dimension")
        check(runtime.pico_model_scratch_floats(model) == scratch_floats, "model scratch size")
        check(runtime.pico_model_compact_scratch_floats(model) == compact_floats, "compact scratch size")
        final = ct.create_string_buffer(size)
        check(runtime.pico_agent_export_checkpoint(agent, final, size) == 0, "reference checkpoint")
        replay_data = (checkpoint.raw, actions, bytes(logits), final.raw)
        if reference is not None:
            check(replay_data == reference, "streaming modes must match mmap exactly")
            # Restore the checkpoint exported by the file-backed mmap agent.
            checkpoint = ct.create_string_buffer(reference[0], size)
        for create, run_batch, count in (
            (runtime.pico_agent_create, runtime.pico_model_run_session_batch, scratch_floats),
            (runtime.pico_agent_create_compact, runtime.pico_model_run_session_batch_compact, compact_floats),
        ):
            restored = ct.c_void_p()
            check(create(model, ct.byref(restored)) == 0, "create restored agent")
            try:
                expected_bytes = (state_dim + count) * ct.sizeof(ct.c_float)
                check(runtime.pico_agent_state_bytes(restored) == expected_bytes, "agent storage size")
                status = runtime.pico_agent_import_checkpoint(restored, checkpoint, size)
                check(status == 0, "import checkpoint")
                replay, replay_logits = run_sequence(runtime, restored, rows[1:], in_dim, out_dim)
                check(replay == actions and bytes(replay_logits) == bytes(logits), "bit-exact replay")
                test_session_batch(runtime, model, restored, agent, rows, run_batch, count)
                # External sessions must leave the restored agent's own state intact.
                saved = ct.create_string_buffer(size)
                status = runtime.pico_agent_export_checkpoint(restored, saved, size)
                check(status == 0 and saved.raw == final.raw, "bit-exact checkpoint after batch")
            finally:
                runtime.pico_agent_destroy(restored)

        state = (ct.c_float * state_dim)()
        run_sequence(runtime, agent, rows[:1], in_dim, out_dim, state=state)
        session_checkpoint = ct.create_string_buffer(size)
        status = runtime.pico_agent_export_state_checkpoint(
            agent, state, state_dim, session_checkpoint, size
        )
        check(status == 0, "export caller-owned state checkpoint")
        check(session_checkpoint.raw == checkpoint.raw, "caller-owned checkpoint compatibility")

        resumed_state = (ct.c_float * state_dim)()
        status = runtime.pico_agent_import_state_checkpoint(
            agent, resumed_state, state_dim, session_checkpoint, size
        )
        check(status == 0 and bytes(resumed_state) == bytes(state), "restore caller-owned state")
        replay, replay_logits = run_sequence(
            runtime, agent, rows[1:], in_dim, out_dim, state=resumed_state
        )
        check(replay == actions and bytes(replay_logits) == bytes(logits), "caller-owned replay")
        source = "buffer" if from_buffer else "file"
        print(f"[PASS] Shared ABI for {model_path.stem}, mode {mode}, {source}")
        return runtime.pico_model_weight_bytes(model), replay_data
    finally:
        runtime.pico_agent_destroy(agent)
        runtime.pico_model_destroy(model)


def test_static_plan(runtime, path):
    # Place tensors before the model, reverse the block order and add a vector
    # that is stored by the loader even though inference never reads it.
    src = path.read_bytes()
    length, = struct.unpack_from("<I", src, 8)
    fields = json.loads(src[12:12 + length])
    payload = src[(12 + length + 7) // 8 * 8:-32]
    tensors = fields["tensors"][::-1]
    bias = next(t for t in tensors if t["name"] == "head_b")
    tensors.append(dict(bias, name="extra"))

    def plan(expected, mode=None):
        header = json.dumps(dict(tensors=tensors, model=fields["model"])).encode()
        body = src[:8] + struct.pack("<I", len(header)) + header
        body += bytes(-len(body) % 8) + payload
        data = body + hashlib.sha256(body).digest()
        req = StaticRequirements()
        if mode is None:
            status = runtime.pico_plan_buffer_static(data, len(data), 1, ct.byref(req))
        else:
            status = runtime.pico_plan_buffer_static_mode(data, len(data), mode, 1, ct.byref(req))
        check(status == expected, "plan with tensors before model")
        return req

    req = plan(0)
    check((req.tensor_count, req.edge_count, req.vector_floats) == (11, 6, 64), "static arrays")
    check(bytes(plan(0, MMAP_STREAM)) == bytes(req), "legacy static plan uses mmap")
    check(plan(0, ROM).vector_floats == 4, "ROM retains the extra vector")
    check((req.state_floats, req.scratch_floats, req.compact_scratch_floats) == (28, 116, 62),
          "static state and scratch")
    check((req.checkpoint_bytes, req.input_floats, req.output_floats) == (184, 13, 4), "static I/O")
    totals = []
    for compact in (0, 1):
        total = ct.c_size_t()
        status = runtime.pico_static_memory_bytes(ct.byref(req), 8, 2, compact, ct.byref(total))
        check(status == 0, "static memory total")
        totals.append(total.value)
    check(totals[0] - totals[1] == 2 * (116 - 62) * ct.sizeof(ct.c_float), "two worker savings")
    block = next(t for t in tensors if t["name"] == "blk1")
    block["name"] = "blk01"
    check(bytes(plan(-3)) == bytes(StaticRequirements()), "noncanonical block cannot replace blk1")
    print("[PASS] Static memory planning with reordered tensors and extra storage")


def test_gru_head(runtime, outputs):
    # H=17 leaves a one-row tail after eight two-row tiles. The 31 logits
    # require more space than the 17 + 6*2 floats used for state and gates.
    tensors, payload = [], bytearray()
    for name, rows, cols in (
        ("w_ih", 51, 5), ("w_hh", 51, 17), ("b_ih", 1, 51), ("b_hh", 1, 51),
        ("head_w", outputs, 17), ("head_b", 1, outputs),
    ):
        tensors.append(dict(name=name, dtype="f16", shape=[rows, cols],
                            offset=len(payload), nbytes=2 * rows * cols))
        for i in range(rows * cols):
            payload.extend(struct.pack("<e", (i % 23 - 11) / 64))
    config = dict(kind="gru", hidden=17, in_dim=5)
    header = json.dumps(dict(model=config, tensors=tensors)).encode()
    body = struct.pack("<4sHHI", b"PICO", 1, 0, len(header)) + header
    body += bytes(-len(body) % 8) + payload
    data = body + hashlib.sha256(body).digest()
    inputs = [[(i + j) / 10 for i in range(5)] for j in range(4)]
    scratch = max(17 + 6 * 2, outputs)
    for mode in (FP32, PACKED, MMAP_STREAM, ROM):
        model, standard, compact = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
        try:
            status = runtime.pico_model_create_from_buffer(data, len(data), mode, 1, ct.byref(model))
            check(status == 0, "load synthetic GRU")
            check(runtime.pico_model_compact_scratch_floats(model) == scratch, "GRU scratch size")
            if mode in (MMAP_STREAM, ROM):
                req = StaticRequirements()
                status = runtime.pico_plan_buffer_static_mode(data, len(data), mode, 1, ct.byref(req))
                # Both modes decode a one-row head_w. Only mmap decodes the biases at load.
                vectors = (17 if outputs == 1 else 0) + (2 * 51 + outputs if mode == MMAP_STREAM else 0)
                check(status == 0 and req.vector_floats == vectors, "single-row storage plan")
                expected = len(payload) + vectors * ct.sizeof(ct.c_float)
                check(runtime.pico_model_weight_bytes(model) == expected, "owned payload plus planned vectors")
            check(runtime.pico_agent_create(model, ct.byref(standard)) == 0, "standard GRU")
            check(runtime.pico_agent_create_compact(model, ct.byref(compact)) == 0, "compact GRU")
            test_session_batch(runtime, model, compact, standard, inputs,
                               runtime.pico_model_run_session_batch_compact, scratch)
            if mode == MMAP_STREAM:
                _, mapped = run_sequence(runtime, standard, inputs, 5, outputs)
            elif mode == ROM:
                _, streamed = run_sequence(runtime, compact, inputs, 5, outputs)
                check(bytes(streamed) == bytes(mapped), "ROM and mmap output logits")
        finally:
            runtime.pico_agent_destroy(compact)
            runtime.pico_agent_destroy(standard)
            runtime.pico_model_destroy(model)
    print(f"[PASS] Compact partial GRU tiles with a {outputs}-logit head in all modes")


def main():
    runtime = bind_runtime(Path(sys.argv[1]))
    test_failed_creation(runtime)
    test_gru_head(runtime, 31)
    test_gru_head(runtime, 1)
    fixtures = Path(__file__).resolve().parent.parent / "fixtures"
    test_static_plan(runtime, fixtures / "connectome_mixed.pico")
    for model, trace, scratch_floats, compact_floats in (
        ("connectome_mixed.pico", "connectome_ref_trace.bin", 4 * 28 + 4, 2 * 28 + 2 * 3),
        ("gru_quant_bias.pico", "gru_quant_bias_trace.bin", 6 * 6 + 4, 6 + 6 * 1),
    ):
        args = runtime, fixtures / model, fixtures / trace, scratch_floats, compact_floats
        test_model(*args, FP32)
        test_model(*args, PACKED, from_buffer=True)
        mapped, reference = test_model(*args, MMAP_STREAM)
        rom, _ = test_model(*args, ROM, reference=reference)
        check(mapped > rom, "ROM skips decoded bias storage")
        if os.name == "posix":
            check(rom == 0, "mapped ROM fixture requires no decoded weights")
        for mode, file_bytes in ((MMAP_STREAM, mapped), (ROM, rom)):
            owned, _ = test_model(*args, mode, from_buffer=True, reference=reference)
            if os.name == "posix":
                check(file_bytes < owned, "file mapping avoids the buffer copy")
            else:
                check(file_bytes == owned, "file fallback retains one payload copy")


if __name__ == "__main__":
    main()
