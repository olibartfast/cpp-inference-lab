# Propose a lab result for Neuriplo

1. Link the exact lab commit, model/export revision, license terms, public inference contract and validation record.
2. Confirm parity claims match their fixture, precision and backend. Keep dataset accuracy claims separate and include the evaluated split/protocol. Keep performance claims tied to hardware, shape and measurement method.
3. Define the smallest platform-facing input/output contract and required runtime assets. State unsupported shapes, devices and preprocessing assumptions.
4. Implement reusable product integration in `neuriplo-tasks`. Keep lab evaluation scripts, experiment fixtures and model-development builds out of the product dependency path.
5. Run the task's own integration and packaging checks. The registry tracks evidence and candidate status, not automatic promotion.
