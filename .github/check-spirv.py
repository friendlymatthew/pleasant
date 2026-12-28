"""Compare the pinned validator's diagnostics with the reviewed shader baseline."""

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
    if match:
        return " ".join((*match.groups(), shader.as_posix()))
    return None


def main(validator, directory):
    shaders = sorted(Path(directory).rglob("*.spv"))
    if not shaders:
        sys.exit("No SPIR-V modules exported")

    baseline = Path(__file__).with_name("spirv-baseline.txt")
    expected = {
        line for line in baseline.read_text().splitlines() if line and not line.startswith("#")
    }
    known = new = 0
    for shader in shaders:
        result = subprocess.run(
            [validator, "--target-env", "vulkan1.4", shader], capture_output=True, text=True
        )
        if result.returncode == 0:
            continue

        entry = layout_failure(shader.relative_to(directory), result.stderr)
        if result.returncode == 1 and entry in expected:
            expected.remove(entry)
            known += 1
            continue

        new += 1
        print(f"Unexpected failure in {shader.name} (exit {result.returncode})")
        print(result.stderr or result.stdout)

    for entry in sorted(expected):
        print(f"Stale baseline entry: {entry}")
    print(
        f"{len(shaders)} shaders checked, {known} known failures, "
        f"{new} unexpected, {len(expected)} stale"
    )
    if known or expected:
        print("Tracking https://github.com/gfx-rs/wgpu/issues/7696")
    return 1 if new or expected else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
