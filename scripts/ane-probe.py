#!/usr/bin/env python3
"""Run an attributable, correctness-checked Core ML component prediction.

This produces a measurement record, not proof of Neural Engine execution.
Use Instruments separately as described in ANE-VERIFICATION.md.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def digest(path):
    path = path.resolve(strict=True)
    h = hashlib.sha256()
    paths = [path] if path.is_file() else sorted(p for p in path.rglob('*') if p.is_file())
    for file in paths:
        if file.is_symlink() or (path.is_dir() and path not in file.resolve().parents):
            raise ValueError('Symlinks are not accepted in a component package.')
        name = file.name if path.is_file() else file.relative_to(path).as_posix()
        h.update(name.encode('utf-8') + b'\0')
        with file.open('rb') as stream:
            while chunk := stream.read(1024 * 1024):
                h.update(chunk)
    return h.hexdigest()


def system_value(key):
    try:
        return subprocess.check_output(['sysctl', '-n', key], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True, type=Path, help='Validated .mlpackage component')
    parser.add_argument('--inputs', required=True, type=Path, help='NPZ named input arrays')
    parser.add_argument('--expected', required=True, type=Path, help='NPZ named reference output arrays')
    parser.add_argument('--record', required=True, type=Path, help='New JSON evidence record')
    parser.add_argument('--revision', required=True, help='Exact checkpoint revision or local identifier')
    parser.add_argument('--component', required=True, help='Name of the validated component')
    parser.add_argument('--policy', required=True, choices=['cpu', 'cpu-ane', 'cpu-gpu', 'all'])
    parser.add_argument('--repeat', type=int, default=10)
    parser.add_argument('--wait', type=int, default=10, help='Seconds to attach Instruments before predictions')
    parser.add_argument('--atol', type=float, default=0.05)
    parser.add_argument('--rtol', type=float, default=0.05)
    args = parser.parse_args()
    if args.repeat < 1 or args.wait < 0 or args.atol < 0 or args.rtol < 0:
        parser.error('repeat must be positive; wait and tolerances must be nonnegative')
    if args.record.exists():
        parser.error('record already exists; choose a new file')
    record = dict(schema=1, revision=args.revision, component=args.component, policy=args.policy,
                  hardware=system_value('machdep.cpu.brand_string'), architecture=platform.machine(),
                  macos=platform.mac_ver()[0], started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  pid=os.getpid(), repeats=args.repeat, atol=args.atol, rtol=args.rtol,
                  ane_evidence='unverified', outcome='blocked', trace_reference=None,
                  profiling_note='No device execution is inferred from a requested policy or this record.')
    try:
        if args.package.suffix != '.mlpackage':
            raise ValueError('Expected an .mlpackage directory.')
        record.update(package_sha256=digest(args.package), inputs_sha256=digest(args.inputs),
                      expected_sha256=digest(args.expected))
        import coremltools as ct
        import numpy as np
        record['coremltools'] = ct.__version__
        units = {'cpu': ct.ComputeUnit.CPU_ONLY, 'cpu-ane': ct.ComputeUnit.CPU_AND_NE,
                 'cpu-gpu': ct.ComputeUnit.CPU_AND_GPU, 'all': ct.ComputeUnit.ALL}
        with np.load(args.inputs, allow_pickle=False) as data:
            inputs = {key: data[key] for key in data.files}
        with np.load(args.expected, allow_pickle=False) as data:
            expected = {key: data[key] for key in data.files}
        if not inputs or not expected:
            raise ValueError('Input and expected-output archives must contain named arrays.')
        model = ct.models.MLModel(str(args.package), compute_units=units[args.policy])
        required_outputs = {feature.name for feature in model.get_spec().description.output}
        if set(expected) != required_outputs:
            raise ValueError('Expected archive must include every model output by name.')
        print(f'PID {os.getpid()}: attach Instruments now; predictions start in {args.wait} seconds.', flush=True)
        time.sleep(args.wait)
        record['prediction_start_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        differences = {}
        for _ in range(args.repeat):
            output = model.predict(inputs)
            for name, reference in expected.items():
                if name not in output:
                    raise ValueError(f'Missing expected output {name!r}.')
                actual = np.asarray(output[name])
                if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
                    raise ValueError(f'Invalid shape or non-finite values for output {name!r}.')
                error = float(np.max(np.abs(actual.astype(float) - reference.astype(float)))) if actual.size else 0.0
                differences[name] = max(differences.get(name, 0.0), error)
                if not np.allclose(actual, reference, atol=args.atol, rtol=args.rtol):
                    raise ValueError(f'Output {name!r} failed the reference tolerance.')
        record['prediction_end_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        record['max_absolute_error'] = differences
        record['outcome'] = 'correctness_check_passed_ane_unverified'
    except Exception as error:
        record['error'] = str(error)
    try:
        with args.record.open('x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.write('\n')
    except OSError as error:
        print(f'Could not write record: {error}', file=sys.stderr)
        return 2
    print(f"{record['outcome']}: {args.record}")
    if record['outcome'] == 'blocked':
        print(record.get('error', 'Unknown error'), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
