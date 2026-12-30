# Add an inference backend

1. Name the target device/runtime versions, precision, supported shapes and required graph or engine format.
2. Preserve the public input/output contract. State any backend-specific constraints such as static spatial shapes, batch profiles, provider selection or engine cache behavior.
3. Run shared model-free tests and the existing backend tests. Compare outputs against the established backend and, where needed, the upstream reference.
4. Measure cold setup/model load separately from warmed inference. State warm-up, repeats, statistic, shape and hardware. Report memory separately when available.
5. Record unsupported configurations and failed profiles. Update the model README, dated validation and registry links.
