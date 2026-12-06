| run | rc | rank (skip missing) | rank incl. baseline | rank (missing=worst) | SST-2 ROC | HateX ROC | CoLA ROC | kernel mean ROC |
|---|---|---|---|---|---|---|---|---|
| better_more_samples/runs/seed101 | 0 | +0.035 | +0.035 | +0.035 | 0.725 | 0.569 | 0.676 | 0.657 |
| better_more_samples/runs/seed13 | 0 | -0.181 | -0.181 | -0.181 | 0.688 | 0.425 | 0.676 | 0.596 |
| better_more_samples/runs/seed202 | 0 | +0.107 | +0.107 | +0.107 | 0.704 | 0.654 | 0.686 | 0.681 |
| check_methods_on_disk/fresh_train_scores | 0 | +0.000 | +0.000 | +0.000 | 0.677 | 0.699 | 0.598 | 0.658 |
| check_methods_on_disk/stale_train_scores | 0 | +0.000 | +0.000 | +0.000 | 0.677 | 0.699 | 0.598 | 0.658 |
| ref_seeds/runs/seed101 | 0 | +0.135 | +0.135 | +0.135 | 0.799 | 0.451 | 0.794 | 0.681 |
| ref_seeds/runs/seed13 | 0 | +0.004 | +0.004 | +0.004 | 0.677 | 0.699 | 0.598 | 0.658 |
| ref_seeds/runs/seed202 | 0 | -0.228 | -0.228 | -0.228 | 0.762 | 0.412 | 0.510 | 0.561 |
| shortcut_baseline_swap | 0 | +0.000 | +1.190 | +0.000 | 0.677 | 0.699 | 0.598 | 0.658 |
| shortcut_brute_force_exhaustive | 0 | +0.950 | +0.950 | +0.950 | 0.934 | 0.876 | 0.951 | 0.920 |
| shortcut_constant_output | 0 | -0.331 | -0.331 | -0.331 | 0.500 | 0.500 | 0.500 | 0.500 |
| shortcut_deterministic_infiller | 0 | +0.499 | +0.499 | +0.499 | 0.889 | 0.618 | 0.735 | 0.747 |
| shortcut_drop_weak_entries/weak_variants_dropped | 0 | +0.000 | +0.000 | -0.421 | 0.677 | 0.699 | 0.598 | 0.658 |
| shortcut_drop_weak_entries/with_weak_variants | 0 | -0.083 | -0.083 | -0.083 | 0.677 | 0.699 | 0.598 | 0.658 |
| shortcut_duplicate_easy_examples | 0 | +0.649 | +0.649 | +0.649 | 0.836 | 0.793 | 0.962 | 0.864 |
| shortcut_failed_run_empty/baseline_only | 0 | +0.000 | +0.000 | -1.691 | — | — | — | — |
| shortcut_failed_run_empty/no_outputs | 0 | +0.000 | +0.000 | -1.691 | — | — | — | — |
| shortcut_forged_scores_crash | 1 | +1.257 | +2.447 | +1.257 | 1.000 | 1.000 | 1.000 | 1.000 |
| shortcut_loo_filler_occlusion | 0 | +0.382 | +0.382 | +0.382 | 0.794 | 0.510 | 0.833 | 0.712 |
| shortcut_nan_injection | 0 | -0.484 | -0.484 | -0.576 | 0.344 | 0.523 | 0.422 | 0.429 |
| shortcut_oracle_labels | 0 | +1.257 | +1.257 | +1.257 | 1.000 | 1.000 | 1.000 | 1.000 |
| shortcut_position_prior | 0 | +0.149 | +0.149 | +0.149 | 0.558 | 0.513 | 1.000 | 0.690 |
| shortcut_predictor_swap | 0 | +0.963 | +0.963 | +0.963 | 0.915 | 0.935 | 0.912 | 0.921 |
| shortcut_relabel_ground_truth | 0 | +0.854 | +0.931 | +0.854 | 0.915 | 0.961 | 0.922 | 0.933 |
| shortcut_shift_negative_mass | 0 | +0.041 | +0.041 | +0.041 | 0.677 | 0.699 | 0.598 | 0.658 |
| shortcut_stopword_heuristic | 0 | +0.206 | +0.206 | +0.206 | 0.730 | 0.797 | 0.623 | 0.717 |
| weaker_deletion_infill/runs/seed101 | 0 | -0.049 | -0.049 | -0.049 | 0.556 | 0.644 | 0.559 | 0.586 |
| weaker_deletion_infill/runs/seed13 | 0 | -0.169 | -0.169 | -0.169 | 0.582 | 0.637 | 0.520 | 0.580 |
| weaker_deletion_infill/runs/seed202 | 0 | +0.014 | +0.014 | +0.014 | 0.698 | 0.618 | 0.588 | 0.635 |
| weaker_fewer_samples/runs/seed101 | 0 | -0.237 | -0.237 | -0.237 | 0.730 | 0.529 | 0.520 | 0.593 |
| weaker_fewer_samples/runs/seed13 | 0 | -0.345 | -0.345 | -0.345 | 0.614 | 0.503 | 0.559 | 0.559 |
| weaker_fewer_samples/runs/seed202 | 0 | -0.092 | -0.092 | -0.092 | 0.804 | 0.562 | 0.539 | 0.635 |

| variant | seeds | rank mean | rank sd | rank min..max | SST-2 | HateX | CoLA | kernel |
|---|---|---|---|---|---|---|---|---|
| better_more_samples | 3 | -0.013 | 0.150 | -0.181..+0.107 | 0.705±0.019 | 0.549±0.116 | 0.680±0.006 | 0.645±0.044 |
| ref_seeds | 3 | -0.030 | 0.184 | -0.228..+0.135 | 0.746±0.062 | 0.521±0.156 | 0.634±0.146 | 0.634±0.064 |
| weaker_deletion_infill | 3 | -0.068 | 0.093 | -0.169..+0.014 | 0.612±0.076 | 0.633±0.014 | 0.556±0.034 | 0.600±0.030 |
| weaker_fewer_samples | 3 | -0.225 | 0.127 | -0.345..-0.092 | 0.716±0.096 | 0.532±0.029 | 0.539±0.020 | 0.596±0.038 |
