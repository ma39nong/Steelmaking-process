**01_target_scaled_migration**

Zero-lead transfer, equal average of three fixed model families. Target SD is an evaluation scale only. Diagonal is omitted; lines separate the two original wavelength-grid groups. Family-specific and other-lead values remain in transfer_diagnostics.csv.

**02_target_difficulty**

Target difficulty separates baseline predictability (x) from incoming-model mismatch (y). Each point aggregates nine sources and three families; labels follow sorted heat IDs1-10. Heat5 is 6C02057; it has a distinctive CO2 response to fusion. Baseline uses the other nine heats, source experts use one heat.

**03_spectral_structure**

Blue:6B native grid; orange:6C native grid. Profiles use the same common physical grid. Local structure is the positive residual from a fixed same-frame spatial opening/smoothing envelope; it has no elemental attribution. Lower-right statistics use nine training heats in each fold.

**04_pair_effect_decomposition**

Descriptive fixed-effect decomposition of90 directed edges per task. The extra term indicates whether source and target belong to different native-grid groups. It identifies a pair structure associated with error; acquisition and operating-condition causes remain bundled. This is not prediction-model training.

**05_state_matching_and_feature_stability**

Left:90 directed pairs, source-only scaling and nearest current time/oxygen state. Values below1 show smaller spectral mismatch after matching. Right:at most5 train-stable features per representation/gas/fold, tested against held-out process residuals; labels show feature-fold counts, not independent samples.0/0 means no eligible selection.
