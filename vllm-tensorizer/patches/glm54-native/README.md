# GLM-5.4 native prerequisites for vLLM 0.35

The `vllm035-glm54` variant keeps vLLM source revision
`4cc0dd4cb95e7cbe783e2532778520cfda95b914` and adds only compiled prerequisites
from [vllm-project/vllm#77220](https://github.com/vllm-project/vllm/pull/77220),
pinned at `2f98c38c50381499e16c0cde6c2a3528cc8362a1`:

- CUDA grouped-top-k routing: recover selected weights from the original scores
  instead of subtracting a rounded bias.
- Rust GLM-loop renderer selection, multimodal model information and prompt-text
  handling, with upstream Rust tests.

The patch changes only `csrc/` and `rust/`. The `lib.rs` hunk is adapted to
preserve 0.35's existing `mm_cache` argument and shared-memory cache handling.
It is applied before building the CUDA wheel and the `vllm-rs` binary. The
GLM-filtered `vllm-chat` and `vllm-server` Rust tests run in the native builder.

The existing `vllm035` variant uses `VLLM_PATCHSET=none`. The variants have
separate image tags and build-cache keys; the final image records the patch set
in `com.coreweave.vllm.patchset` alongside the upstream source revision.

This image alone cannot serve GLM-5.4. After the multi-architecture build is
published, a separate `infr` PR must pin its image digest and backport the Python
model/config, attention, quantization, KV-cache and speculative-decoding changes.
That PR must reconcile the existing CoreWeave patches and qualify Dynamo
integration. Exclude the native changes already included here when backporting
the rest of #77220. In particular, rebuilding vLLM's Rust frontend does not by
itself add GLM-5.4 multimodal preprocessing to Dynamo's separate frontend.

These are native prerequisites from the public PR, not a reproduction of the
private source revision embedded in `vllm/vllm-openai:glm54`. GPU correctness and
performance validation remain downstream requirements.
