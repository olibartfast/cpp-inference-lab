# Port an upstream model

1. Pin the source revision, export/checkpoint and license. Read the upstream inference call path, not just the model class.
2. Write down input/output names, shapes, dtype, units, preprocessing, postprocessing, resize rules and dynamic axes. Mark unknown values.
3. Run upstream on a small fixed input and save hashes plus intermediate outputs needed to isolate drift. Keep external assets out of Git unless their terms and size make tracking appropriate.
4. Port the smallest end-to-end inference slice in the model's existing C++ style. Test deterministic preprocessing/postprocessing without weights where possible.
5. Compare identical tensors and outputs with upstream at declared precision-specific tolerances. Record command, environment, errors and any unverified paths.

Start with the model's README and `AGENTS.md`. This procedure does not choose a common backend for the lab.
