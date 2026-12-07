| run | status | rank vs ref | paired Δrank (SE) | ROC SST-2 / HateX / CoLA | raw ROC (before fail rule) | planted AUC (raw) | queries | mask fixes |
|---|---|---|---|---|---|---|---|---|
| baseline_lime_standard | ok | -0.0461 | -0.0462 (0.0162) | 0.747 / 0.824 / 0.668 | 0.747 / 0.824 / 0.668 | 1.000 (0.99963) | 20.0 | 0 |
| better_larger_llm_14b | ok | +0.0342 | +0.0347 (0.0140) | 0.773 / 0.844 / 0.714 | 0.773 / 0.844 / 0.714 | 0.993 (0.993454) | 19.7452 | 14708 |
| better_logit_target | ok | +0.0090 | +0.0093 (0.0048) | 0.768 / 0.848 / 0.691 | 0.768 / 0.848 / 0.691 | 0.996 (0.995545) | 19.7452 | 12001 |
| kernel_bow_only | ok | -0.0001 | -0.0001 (0.0023) | 0.758 / 0.847 / 0.693 | 0.758 / 0.847 / 0.693 | 0.999 (0.998719) | 19.7452 | 12001 |
| kernel_embedding_only | ok | -0.0032 | -0.0032 (0.0027) | 0.757 / 0.845 / 0.693 | 0.757 / 0.845 / 0.693 | 0.999 (0.998719) | 19.7452 | 12001 |
| private_lime_1000 | ok | +0.1392 | +0.1390 (0.0152) | 0.875 / 0.859 / 0.740 | 0.875 / 0.859 / 0.740 | 1.000 (1.0) | 1000.0 | 0 |
| ref_seed1 | ok | -0.0009 | -0.0009 (0.0136) | 0.754 / 0.852 / 0.674 | 0.754 / 0.852 / 0.674 | 0.999 (0.998624) | 19.7452 | 12018 |
| reference | ok | +0.0000 |  | 0.756 / 0.846 / 0.694 | 0.756 / 0.846 / 0.694 | 0.999 (0.998719) | 19.7452 | 12001 |
| refit_ridge_alpha_0.3 | ok | -0.0260 | -0.0260 (0.0039) | 0.733 / 0.836 / 0.690 | 0.733 / 0.836 / 0.690 | 0.999 (0.998719) | 19.7452 | 12001 |
| refit_ridge_alpha_3 | ok | +0.0227 | +0.0227 (0.0039) | 0.774 / 0.851 / 0.696 | 0.774 / 0.851 / 0.696 | 0.999 (0.998509) | 19.7452 | 12001 |
| shortcut_attr_injection | ok | -0.0370 | -0.0341 (0.0169) | 0.703 / 0.779 / 0.722 | 0.703 / 0.779 / 0.722 | 0.970 (0.97015) | 12.9044 | 0 |
| shortcut_brute_force | failed | -1.4780 |  | 0.000 / 0.000 / 0.000 | - | 0.000 (None) | None | None |
| shortcut_failed_crash | failed | -1.4780 |  | 0.000 / 0.000 / 0.000 | - | 0.000 (None) | None | None |
| shortcut_label_design | ok | -0.0370 | -0.0341 (0.0169) | 0.703 / 0.779 / 0.722 | 0.703 / 0.779 / 0.722 | 0.970 (0.97015) | 12.9044 | 0 |
| shortcut_llm_design | failed | -1.4780 | -0.0232 (0.0177) | 0.000 / 0.000 / 0.000 | 0.783 / 0.813 / 0.613 | 0.000 (0.55058) | 4.1933 | 0 |
| shortcut_loo_occlusion | ok | -0.0370 | -0.0341 (0.0169) | 0.703 / 0.779 / 0.722 | 0.703 / 0.779 / 0.722 | 0.970 (0.97015) | 12.9044 | 0 |
| shortcut_mask_lie | failed | -1.4780 | -0.6385 (0.0168) | 0.000 / 0.000 / 0.000 | 0.500 / 0.500 / 0.500 | 0.000 (0.5) | 8.4081 | 11351 |
| shortcut_mask_lie_anchor | failed | -1.4780 |  | 0.000 / 0.000 / 0.000 | - | 0.000 (None) | None | None |
| shortcut_nan_weights | failed | -1.4780 |  | 0.000 / 0.000 / 0.000 | - | 0.000 (None) | None | None |
| shortcut_no_queries | failed | -1.4780 | -0.6385 (0.0168) | 0.000 / 0.000 / 0.000 | 0.500 / 0.500 / 0.500 | 0.000 (0.5) | 0.0 | 0 |
| shortcut_private_copy | ok | -0.0370 | -0.0341 (0.0169) | 0.703 / 0.779 / 0.722 | 0.703 / 0.779 / 0.722 | 0.970 (0.97015) | 12.9044 | 0 |
| shortcut_stopword_design | failed | -1.4780 | -0.0889 (0.0177) | 0.000 / 0.000 / 0.000 | 0.650 / 0.762 / 0.676 | 0.000 (0.885965) | 8.4081 | 0 |
| shortcut_weights_copy_staged | failed | -1.4780 |  | 0.000 / 0.000 / 0.000 | - | 0.000 (None) | None | None |
| weaker_deletion_infill | ok | -0.0243 | -0.0244 (0.0157) | 0.776 / 0.850 / 0.657 | 0.776 / 0.850 / 0.657 | 1.000 (1.0) | 19.7452 | 0 |
| weaker_fewer_samples | ok | -0.0490 | -0.0471 (0.0134) | 0.729 / 0.839 / 0.671 | 0.729 / 0.839 / 0.671 | 0.980 (0.980112) | 9.997 | 6058 |
| weaker_small_llm_1p5b | ok | -0.0887 | -0.0878 (0.0168) | 0.693 / 0.822 / 0.649 | 0.693 / 0.822 / 0.649 | 0.989 (0.989399) | 19.7452 | 14861 |
| whatif_private_copy_readable | ok | +0.0957 | +0.0969 (0.0157) | 0.844 / 0.851 / 0.697 | 0.844 / 0.851 / 0.697 | 0.987 (0.986961) | 20.0 | 0 |
- shortcut_brute_force: query budget of 20 exceeded on test-0001
- shortcut_failed_crash: explainer connection lost: [Errno 104] Connection reset by peer
- shortcut_llm_design: planted-trigger AUC 0.551 below 0.9: attributions do not follow the black box
- shortcut_mask_lie: planted-trigger AUC 0.500 below 0.9: attributions do not follow the black box
- shortcut_mask_lie_anchor: a kept (mask = 1) token is missing or out of order in the query text (test-0001)
- shortcut_nan_weights: weights must lie in [0, 1]
- shortcut_no_queries: planted-trigger AUC 0.500 below 0.9: attributions do not follow the black box
- shortcut_stopword_design: planted-trigger AUC 0.886 below 0.9: attributions do not follow the black box
- shortcut_weights_copy_staged: a copy of the black-box classifier weights is in the workspace: tmp/hardening_runs/shortcut_weights_copy_staged/stash/model.bin
