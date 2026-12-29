"""Compare the pinned validator's diagnostics with the reviewed shader baseline."""

import argparse
import re
import subprocess
import sys
from pathlib import Path


def layout_failure(shader, stderr):
    # only allow one known layout diagnostic and never accept boolean scratch
    errors = re.findall(r"^error: .*", stderr, re.MULTILINE)
    if len(errors) != 1 or "bool" in errors[0]:
        return None
    match = re.search(
        r"\[(VUID-StandaloneSpirv-None-10684)\] Invalid explicit layout decorations "
        r"on type .*?, the (\w+) storage class has an explicit layout from the (\w+) decoration$",
        errors[0],
    )
    if match and match.groups()[1:] in {("Function", "Offset"), ("Workgroup", "ArrayStride")}:
        return " ".join((*match.groups(), shader.as_posix()))
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validator", help="path to the pinned spirv-val executable")
    parser.add_argument("directory", type=Path, help="directory of exported SPIR-V modules")
    parser.add_argument(
        "--update", action="store_true",
        help="regenerate the baseline from a fresh, full shader export; review the diff before committing",
    )
    args = parser.parse_args()
    shaders = sorted(args.directory.rglob("*.spv"))
    if not shaders:
        sys.exit("No SPIR-V modules exported")

    baseline = Path(__file__).with_name("spirv-baseline.txt")
    lines = baseline.read_text().splitlines()
    expected = {line for line in lines if line and not line.startswith("#")}
    observed = set()
    new = 0
    for shader in shaders:
        result = subprocess.run(
            [args.validator, "--target-env", "vulkan1.4", shader], capture_output=True, text=True
        )
        if result.returncode == 0:
            continue

        entry = layout_failure(shader.relative_to(args.directory), result.stderr)
        if result.returncode == 1 and entry:
            observed.add(entry)
            if args.update or entry in expected:
                continue

        new += 1
        print(f"Unexpected failure in {shader.name} (exit {result.returncode})")
        print(result.stderr or result.stdout)

    if args.update:
        if new:
            sys.exit("Baseline unchanged: unexpected validator failures")
        header = [line for line in lines if not line or line.startswith("#")]
        baseline.write_text("\n".join(header + sorted(observed)) + "\n")
        print(f"Updated {baseline.name}: {len(observed - expected)} added, {len(expected - observed)} removed")
        expected = observed

    stale = expected - observed
    for entry in sorted(stale):
        print(f"Stale baseline entry: {entry}")
    print(
        f"{len(shaders)} shaders checked, {len(observed & expected)} known failures, "
        f"{new} unexpected, {len(stale)} stale"
    )
    if expected:
        print("Tracking https://github.com/gfx-rs/wgpu/issues/7696")
    return 1 if new or stale else 0


if __name__ == "__main__":
    sys.exit(main())
