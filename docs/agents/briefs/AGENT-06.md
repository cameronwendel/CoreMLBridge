# Agent 06 brief — Modern Model Architectures (P1)

Worktree: `${COREML_WORKSPACE}/worktrees/agent-06-arch`
Branch: `feature/06-architectures` (Hermes fast-forwards to integration tip carrying this brief; verify HEAD + clean first).
Read first: `docs/MASTER-STATUS.md`, `docs/INTERFACES.md` (ModelState yours), `docs/KNOWN-LIMITATIONS.md`, `README.md` media table, `Python/bridge/decoders.py`, `encoders.py`, `modalities.py`, `whisper_bridge.py`, `clip_bridge.py`.

Owned: `docs/agents/AGENT-06.md`, `docs/agents/ARCH-MATRIX-06.md`, new `Python/bridge/state*.py`, new `Python/tests/test_state*.py`.
Forbidden: edits to decoders/encoders/pipeline (patch specs only), shared docs, other agents' files, downloads, swift builds, `scripts/test.sh`, benchmarks.

Slice:
1. Evidence matrix per target citing exact code/config: dense Qwen/Llama/Mistral, Granite 4.0 H Hybrid (separate from dense Granite), MoE, Mamba SSM, ViT, Whisper, Qwen3.5/VLM, CLIP, small latent diffusion. For each: current handling, missing mechanism (KV cache/GQA/SWA/RoPE/MoE routing/recurrent state/multimodal fusion/preproc/chat template/sampling), specific diagnostic. Check installed transformers version in shared venv; transformers 4.57.3 lacks Qwen3.5 loader — record gap, do not invent one.
2. Implement `ModelState` + tiny synthetic KV/recurrent cache in new module with reset-correctness tests pos+neg (session A state never leaks to B; reset between sessions).
3. Prefill/decode measurement plan only (no benchmark run).
Track all 10 handoff criteria honestly; most BLOCKED pending owner-approved checkpoints. Fallback-only execution never counts as full Core ML conversion.

Tests narrow only: `PYTHONPATH=<worktree>/Python:<worktree>/Python/tests "${COREML_WORKSPACE}/CoreMLBridge/.venv/bin/python" -m unittest <your test module>`; record exact command/counts/exit.
Report `docs/agents/AGENT-06.md` mandated format, READY FOR REVIEW max never ACCEPTED. Commit owned explicit paths only (never -A). Return tip, files, tests, blockers.
