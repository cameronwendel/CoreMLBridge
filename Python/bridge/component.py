"""Fixed-shape Torch component capture and saved-package parity checks."""
import shutil


def reference(wrapper, sample):
    import torch
    with torch.no_grad():
        return wrapper(*(torch.from_numpy(x) for x in sample.values())).detach().cpu().numpy()


def export(wrapper, samples, path, key, check=None, ane_candidate=False):
    import torch
    import coremltools as ct
    import numpy as np
    if len(samples) < 2:
        raise ValueError("Component capture requires a second validation input.")
    expected = [reference(wrapper, sample) for sample in samples]
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, tuple(torch.from_numpy(x) for x in samples[0].values()),
                                 check_trace=False)
    for sample, target in zip(samples, expected):
        actual = reference(traced, sample)
        if (target.shape != actual.shape or not np.isfinite(target).all()
                or not np.allclose(target, actual, atol=1e-4, rtol=1e-3)):
            raise ValueError(f"{key} graph capture does not match the source.")
    failures = []
    for precision in (ct.precision.FLOAT16, ct.precision.FLOAT32):
        try:
            converted = ct.convert(traced, source="pytorch", convert_to="mlprogram",
                inputs=[ct.TensorType(name=k, shape=x.shape, dtype=x.dtype.type) for k, x in samples[0].items()],
                outputs=[ct.TensorType(name=key, dtype=np.float32)], compute_precision=precision,
                minimum_deployment_target=ct.target.macOS14, skip_model_load=True)
            converted.save(str(path))
            saved = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
            results = []
            for sample, target in zip(samples, expected):
                actual = saved.predict(sample)[key]
                if (actual.shape != target.shape or not np.isfinite(actual).all()
                        or not np.allclose(actual, target, atol=0.02, rtol=0.02)
                        or (check is not None and not check(actual, target))):
                    raise ValueError(f"Reloaded {key} differs from the source.")
                results.append(actual)
            # A candidate is optional; original validated package remains the fallback.
            try:
                if not ane_candidate:
                    raise ValueError("Candidate not enabled for this component")
                from .ane_lowering import export_candidate
                candidate_path = path.with_name(path.stem + ".ane.mlpackage")
                export_candidate(traced, samples, candidate_path, key,
                                 "float16" if precision == ct.precision.FLOAT16 else "float32",
                                 check=check)
            except Exception:
                pass
            # Capture only after this component has passed saved-package parity.
            # A sidecar belongs to this specific package, not the entire model.
            graph_path = path.with_suffix(".graph.json")
            temporary_graph = path.with_suffix(".graph.json.tmp")
            try:
                from .graph import dumps_graph
                from .graph_capture import graph_from_torchscript
                args = tuple(torch.from_numpy(x) for x in samples[0].values())
                graph = graph_from_torchscript(traced, args)
                temporary_graph.write_text(dumps_graph(graph), encoding="utf-8")
                temporary_graph.replace(graph_path)
            except Exception:
                try:
                    temporary_graph.unlink(missing_ok=True)
                except OSError:
                    pass
            return results
        except Exception as exc:
            failures.append(f"{precision}: {exc}"[:350])
            shutil.rmtree(path, ignore_errors=True)
    raise ValueError(" / ".join(failures))
