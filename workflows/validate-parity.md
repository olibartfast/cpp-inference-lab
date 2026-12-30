# Validate numerical parity

1. Pin the upstream source revision, graph/export, checkpoint and input. Record their hashes where available.
2. Confirm both paths receive the same tensor values, shape, layout and dtype. Compare decode/preprocessing separately from model output.
3. Declare tolerance and precision before comparison. Compare finite values, max and mean absolute error, and task-relevant outputs such as top-k, disparity or pose where appropriate.
4. Keep stage outputs when end-to-end error can compound. A failure should identify the earliest mismatching stage.
5. Repeat after fixing the cause. Record exact commands, environment and limits. Do not call dataset accuracy or performance a parity result.
