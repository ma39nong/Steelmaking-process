**01_predictor_comparison**

Zero-lead, ten-heat errors. Blue: each held-out heat; red diamond: equal-heat mean. Policies select using inner heats. All candidate results remain in Phase3 tables.

**02_lead_and_increment**

Matched source times and target-time baselines at 0/15/30 s. Bottom: mean per-heat gain over process-only policy with descriptive 95% heat-bootstrap intervals. Lead is not a physical transport delay.

**03_transfer_spectral**

Fixed single-source spectral models, zero lead. Diagonal omitted because fitted values are not transfer validation. Heat index is mapped in heat_index.csv. Top 2% may saturate the common gas-specific color scale. Complete numeric matrices include every lead and failure.

**03_transfer_fusion**

Fixed single-source fusion models, zero lead. Diagonal omitted because fitted values are not transfer validation. Heat index is mapped in heat_index.csv. Top 2% may saturate the common gas-specific color scale. Complete numeric matrices include every lead and failure.

**04_all_heat_curves_1**

Zero-lead packet replay for all ten heats (page 1). Gray region: final 60 s beyond the primary common-source support; it is retained in extended-domain evaluation. Initial 59-frame warmup has no prediction.

**04_all_heat_curves_2**

Zero-lead packet replay for all ten heats (page 2). Gray region: final 60 s beyond the primary common-source support; it is retained in extended-domain evaluation. Initial 59-frame warmup has no prediction.

**05_heat_stability**

Ten held-out heats receive equal weight. Pure optical failures remain visible. IDs map to heat_index.csv.

**06_ablation_robustness**

Matched seed42 input ablations and fixed-checkpoint synthetic stresses, zero lead. No final model re-selection. Stress amplitudes are registered diagnostics, not calibrated fault rates. Full per-heat values and all leads accompany the figure.

**07_replay_latency**

Local accelerated replay. Each packet predicts pure/final/time/process tasks at all three leads; kernel warmup and checkpoint loading are reported separately. GPU synchronization is inside the timer. This measures software latency, not sensor or plant integration.

**08_actual_deployment_architecture**

Actual full-ten future-use fit selected by training OOF scores: main XGBoost fusion, separate optical GRU/FFT-MLP references and saved ten-source expert collections. Expert collections are available controls; they are not claimed as the selected deployment winner. This full-ten fit is separate from strict nested generalization results.

**09_ensemble_comparison**

All ten heat-level gains against C0 with matched input conditions. Red diamond is equal-heat mean. Fixed strategies are descriptive comparisons; selected uses inner-fold choice. Failed equal and group combinations remain visible.

**10_causal_expert_weights**

Causal hybrid T1 candidate, fusion input, CO at zero lead, every held-out heat. Current distance and train-only reliability determine weights. This diagnostic candidate was not chosen by the formal inner selector; smooth routing is not evidence of improved prediction. The held-out source has zero weight.
