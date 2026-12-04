# Qwen4 35B-A3B quality

- **GPU against the CPU reference:** final-position logits over 64 positions,
  cosine 0.9909 minimum and 0.9968 mean, top-1 agreement 0.938.
- **Sparse WMMA attention at 16 heads against the previous sparse path:** KL
  0.0054 mean on a 3,473-token real-text prompt, top-1 identical; the F16
  residual mode shows the same 0.005 against its exact counterpart.
- **GDN convolution in the projection epilogue:** bit-identical logits.
- **Two-bank NPU prefill against GPU-only:** KL 0.0066 mean and 0.068 maximum over
  the last 64 positions of a 12,646-token real-text prompt, top-1 agreement
  0.969. It is not bit-identical, so greedy text can differ.
- Needle-in-a-haystack, perplexity and task scores are not measured.
