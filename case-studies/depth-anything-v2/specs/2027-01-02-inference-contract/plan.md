# Depth Anything V2 Metric contract plan

1. Pin one indoor or outdoor Metric Small Hugging Face checkpoint revision and record its hash,
   export toolchain, and exported ONNX hash.
2. Inspect the pinned ONNX names, ranks, dimensions, and dtypes against `pixel_values` and
   `predicted_depth`; record the exact input resolution and dynamic axes.
3. Keep the existing model-free preprocessing/postprocessing tests as the deterministic contract
   gate, extending them only if a contract discrepancy is found.
4. Compare staged C++ preprocessing, ONNX output, and final metre depth with the matching upstream
   Python path on one pinned real image and declared CPU provider/tolerance.
5. If TensorRT is evaluated, use the same fixed-shape ONNX artifact, record engine build separately,
   compare cached inference with Python ONNX Runtime, and state hardware and repeat method.

The current packet documents the contract and current tests. It does not change model or backend
behavior.
