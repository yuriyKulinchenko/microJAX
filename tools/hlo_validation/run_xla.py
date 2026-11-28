import glob
import os
import sys

import numpy as np
from jaxlib import _jax, xla_client

DTYPES = {"F32": np.float32, "F64": np.float64, "I32": np.int32, "I64": np.int64, "BOOL": np.bool_}
TOLERANCE = 1e-4
FD_EPSILON = 1e-2
FD_TOLERANCE = 2e-2


def read_arrays(path):
    arrays = []
    with open(path) as f:
        for line in f:
            tokens = line.split()
            dtype, rank = tokens[0], int(tokens[1])
            shape = tuple(int(t) for t in tokens[2:2 + rank])
            values = np.array([float(t) for t in tokens[2 + rank:]], dtype=np.float64)
            arrays.append(values.reshape(shape).astype(DTYPES[dtype]))
    return arrays


class DLPackCapsule:
    def __init__(self, capsule):
        self.capsule = capsule

    def __dlpack__(self, **kwargs):
        return self.capsule

    def __dlpack_device__(self):
        return (1, 0)


client = xla_client.make_cpu_client()
device = client.devices()[0]


def to_device(array):
    return _jax.dlpack_managed_tensor_to_buffer(np.ascontiguousarray(array).__dlpack__(), device, None)


def to_host(buffer):
    return np.from_dlpack(DLPackCapsule(_jax.buffer_to_dlpack_managed_tensor(buffer)))


def compile_module(path):
    with open(path) as f:
        return client.compile_and_load(f.read(), client.devices())


def execute(executable, inputs):
    return [to_host(b) for b in executable.execute([to_device(x) for x in inputs])]


def finite_difference_error(forward, inputs, gradients):
    loss = lambda xs: float(execute(forward, xs)[0])
    worst = 0.0
    for k, x in enumerate(inputs):
        if not np.issubdtype(x.dtype, np.floating):
            continue
        for i in range(x.size):
            plus = [a.copy() for a in inputs]
            minus = [a.copy() for a in inputs]
            plus[k].flat[i] += FD_EPSILON
            minus[k].flat[i] -= FD_EPSILON
            numeric = (loss(plus) - loss(minus)) / (2 * FD_EPSILON)
            analytic = float(gradients[k].flat[i])
            worst = max(worst, abs(numeric - analytic) / max(1.0, abs(numeric)))
    return worst


def check_case(out_dir, name):
    executable = compile_module(os.path.join(out_dir, name + ".mlir"))
    inputs = read_arrays(os.path.join(out_dir, name + ".inputs"))
    expected = read_arrays(os.path.join(out_dir, name + ".expected"))
    outputs = execute(executable, inputs)

    if len(outputs) != len(expected):
        return False, f"expected {len(expected)} outputs, XLA returned {len(outputs)}"
    for k, (output, reference) in enumerate(zip(outputs, expected)):
        if output.shape != reference.shape:
            return False, f"output {k}: shape {output.shape}, VM shape {reference.shape}"
        if not np.allclose(output.astype(np.float64), reference.astype(np.float64), rtol=TOLERANCE, atol=TOLERANCE):
            return False, f"output {k}: XLA {np.ravel(output)[:4]}, VM {np.ravel(reference)[:4]}"

    if "_grad" not in name:
        return True, "matches VM"

    forward = compile_module(os.path.join(out_dir, name.split("_grad")[0] + ".mlir"))
    error = finite_difference_error(forward, inputs, outputs)
    return error <= FD_TOLERANCE, f"matches VM, finite-difference relative error {error:.1e}"


def main():
    if len(sys.argv) != 2:
        print("usage: python run_xla.py <export directory>")
        sys.exit(1)

    out_dir = sys.argv[1]
    names = sorted(os.path.basename(p)[:-len(".mlir")] for p in glob.glob(os.path.join(out_dir, "*.mlir")))
    passed = failed = 0

    for name in names:
        try:
            ok, note = check_case(out_dir, name)
        except Exception as e:
            ok, note = False, str(e).strip().splitlines()[0][:400]

        if ok:
            passed += 1
            print(f"ok    {name} ({note})")
        else:
            failed += 1
            print(f"FAIL  {name}: {note}")

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
