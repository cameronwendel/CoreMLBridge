"""Guarded executable MIL lowering for optional benchmark candidates.

The candidate is separate from the original package. A successful conversion
and CPU parity check do not establish hardware placement or a speedup.
"""
import shutil
from pathlib import Path


def lower_program(program):
    """Rewrite fixed-shape, constant-weight rank-three linear projections.

    Returns the number of rewrites. Unknown shapes, dynamic weights, nested
    control-flow are left alone. Multiple consumers retain the original layout.
    """
    import numpy as np
    from coremltools.converters.mil.mil import Builder as mb
    from coremltools.converters.mil.mil.scope import ScopeInfo

    count = 0
    for block in program.functions.values():
        for linear in list(block.operations):
            if linear.op_type != 'linear':
                continue
            shape = linear.x.shape
            weight, bias = linear.weight.val, linear.bias.val
            if (len(shape) != 3 or any(not isinstance(d, (int, np.integer)) or d <= 0 for d in shape)
                    or weight is None or bias is None or weight.ndim != 2
                    or bias.shape != (weight.shape[0],) or shape[2] != weight.shape[1]
                    or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
                continue
            # Fuse a following transpose only if no other use observes the
            # original layout. Otherwise restore it before replacing linear.
            consumers = list(linear.outputs[0].child_ops)
            trans = consumers[0] if len(consumers) == 1 else None
            fuse = (linear.outputs[0] not in block.outputs and trans is not None
                    and trans.op_type == 'transpose' and trans.perm.val is not None
                    and list(trans.perm.val) == [0, 2, 1])
            old_op = trans if fuse else linear
            old_var = old_op.outputs[0]
            scopes = [ScopeInfo(source=source, data=data) for source, data in linear.scopes.items()]
            with block, mb.scope(*scopes):
                x = mb.transpose(x=linear.x, perm=[0, 2, 1], before_op=linear)
                x = mb.expand_dims(x=x, axes=[2], before_op=linear)
                x = mb.conv(x=x, weight=weight.reshape(weight.shape[0], weight.shape[1], 1, 1),
                            bias=bias, before_op=linear)
                kwargs = {"name": old_var.name} if fuse else {}
                x = mb.squeeze(x=x, axes=[2], before_op=linear, **kwargs)
                if not fuse:
                    x = mb.transpose(x=x, perm=[0, 2, 1], name=old_var.name, before_op=linear)
                if not block.try_replace_uses_of_var_after_op(anchor_op=old_op, old_var=old_var, new_var=x):
                    raise ValueError('MIL output replacement failed')
                block.remove_ops([trans, linear] if fuse else [linear])
            count += 1
    program.validate()
    return count


def export_candidate(traced, samples, path, output_name, precision='float32', check=None):
    """Save a source-validated candidate or return None; never change the original.

    Samples are ordered dictionaries of numpy inputs in traced argument order.
    At least two samples are required. Conversion, loading, or parity failure
    removes the candidate and leaves callers free to use the original.
    """
    import coremltools as ct
    import numpy as np
    import torch
    path = Path(path)
    if len(samples) < 2 or precision not in ('float16', 'float32') or path.exists():
        return None
    try:
        types = [ct.TensorType(name=k, shape=v.shape, dtype=v.dtype.type) for k, v in samples[0].items()]
        with torch.no_grad():
            expected = [traced(*(torch.from_numpy(v) for v in sample.values())).detach().cpu().numpy()
                        for sample in samples]
        if any(not np.isfinite(v).all() for v in expected):
            return None
        program = ct.convert(traced, source='pytorch', convert_to='milinternal', inputs=types,
            outputs=[ct.TensorType(name=output_name, dtype=np.float32)],
            minimum_deployment_target=ct.target.macOS14,
            compute_precision=ct.precision.FLOAT32 if precision == 'float32' else ct.precision.FLOAT16)
        count = lower_program(program)
        if not count:
            return None
        # This coremltools pass can fail on reductions without explicit axes.
        # The standard merge-consecutive-transposes/reshapes passes remain enabled.
        pipeline = ct.PassPipeline.DEFAULT
        pipeline.remove_passes({'common::reduce_transposes'})
        candidate = ct.convert(program, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS14,
                               compute_precision=ct.precision.FLOAT32 if precision == 'float32' else ct.precision.FLOAT16,
                               pass_pipeline=pipeline, skip_model_load=True)
        candidate.save(str(path))
        saved = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)
        for sample, target in zip(samples, expected):
            actual = saved.predict(sample)[output_name]
            if (actual.shape != target.shape or not np.isfinite(actual).all()
                    or not np.allclose(actual, target, atol=0.02, rtol=0.02)
                    or (check is not None and not check(actual, target))):
                raise ValueError('Candidate differs from source')
        return {'rewrites': count, 'transform': 'linear_to_conv1x1', 'sourceParitySamples': len(samples)}
    except Exception:
        shutil.rmtree(path, ignore_errors=True)
        return None


def export_text_candidate(traced, snapshot, path, metadata, progress):
    """Build two distinct fixed-length text probes and export a candidate."""
    import numpy as np
    length, vocab = metadata['length'], metadata['vocabSize']
    ids = np.arange(length, dtype=np.int32).reshape(1, length) % vocab
    mask = np.ones_like(ids)
    masked = ids.copy()
    masked[0, -1] = metadata['padID']
    masked_mask = mask.copy()
    masked_mask[0, -1] = 0
    samples = [{'input_ids': ids, 'attention_mask': mask},
               {'input_ids': masked, 'attention_mask': masked_mask}]
    progress('Checking optional optimized text candidate')
    key = 'embedding' if metadata['task'] == 'embedding' else 'logits'
    def task_check(actual, target):
        if metadata['task'] in ('classification', 'generation'):
            return bool(np.array_equal(np.argmax(actual, axis=-1), np.argmax(target, axis=-1)))
        if metadata['task'] == 'embedding':
            a, b = actual.reshape(-1), target.reshape(-1)
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            return bool(denom > 0 and np.dot(a, b) / denom >= 0.999)
        return False
    return export_candidate(traced, samples, path, key, metadata.get('precision', 'float32'),
                            check=task_check)
