**01_A_method_comparison**

Zero lead, ten outer heats. Blue points: individual heat; red diamond: equal-heat mean. Every policy uses only inner whole-heat validation. hist5 is the primary expression; shape_bright is a prespecified sensitivity control. Both use identical expressions across A0-A3.

**02_A_paired_gains**

Primary hist5, zero lead. Mean of ten per-heat percentage gains with 2000-resample descriptive heat-bootstrap intervals. All ten heat-deletion results are retained; no special handling of any single heat.

**03_matched_input_addition**

Whole-heat nested Ridge comparison, zero lead. Optical columns and hist5 history are identical before and after process addition; all arms tune lambda on the same grid. Flow denotes causal2s/10s oxygen differences. The separate single-source controlled matrix is in matched_single_source_transfer.csv.

**04_correction_error_geometry**

For the selected A3 correction, compare against global at the same lambda. Before clipping, MSE change equals -2 gamma E[e delta] + gamma^2 E[delta^2]. The first term rewards alignment; the second penalizes correction amplitude. Clipping changes are saved separately. Heat indices use sorted official heat IDs.

**05_B_trigger_and_predictions**

All ten outer heats at zero lead. Shading marks outputs for which training-only signal and gain gates triggered an optical correction. Otherwise the method is exactly the process baseline. Two CO2 outputs trigger; no CO output triggers. Inner gain gates also compare against a state-only residual calibration control.
