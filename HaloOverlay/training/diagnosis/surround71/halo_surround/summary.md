# halo surround energy vectors

chunk 1.00 s, 600 chunks: 6.10 ms/chunk mean, 6.71 ms p95, VRAM peak n/a (no CUDA model)

Angles in degrees, distance in metres. NaN = the adapter does not output that quantity.

## overall

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| all     |        904 |          0.813 |        0.813 |            0.838 |         nan |                 nan |              nan |   37.192 |       6.489 |         0.672 |         0.678 |          27.233 |             0.178 |                0.822 |            nan |          nan |             nan |

## condition

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| bg      |        200 |          1.000 |        1.000 |            0.610 |         nan |                 nan |              nan |   24.157 |       5.204 |         0.790 |         0.805 |          18.007 |             0.119 |                0.879 |            nan |          nan |             nan |
| multi   |        504 |          0.665 |        0.665 |            0.982 |         nan |                 nan |              nan |   64.535 |      56.252 |         0.406 |         0.409 |          46.355 |             0.324 |                0.675 |            nan |          nan |             nan |
| single  |        200 |          1.000 |        1.000 |            0.962 |         nan |                 nan |              nan |    4.429 |       4.544 |         1.000 |         1.000 |           4.429 |             0.000 |                1.000 |            nan |          nan |             nan |

## acoustics

| value    |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:---------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| atten    |        228 |          0.789 |        0.789 |            0.822 |         nan |                 nan |              nan |   42.265 |       6.589 |         0.644 |         0.650 |          29.106 |             0.205 |                0.795 |            nan |          nan |             nan |
| dry      |        227 |          0.881 |        0.881 |            0.881 |         nan |                 nan |              nan |   36.825 |       6.450 |         0.675 |         0.680 |          26.901 |             0.188 |                0.812 |            nan |          nan |             nan |
| occluded |        229 |          0.782 |        0.782 |            0.821 |         nan |                 nan |              nan |   37.003 |       6.205 |         0.648 |         0.648 |          28.555 |             0.174 |                0.824 |            nan |          nan |             nan |
| room     |        220 |          0.800 |        0.800 |            0.826 |         nan |                 nan |              nan |   32.614 |       6.540 |         0.722 |         0.733 |          24.348 |             0.141 |                0.861 |            nan |          nan |             nan |

## snr_db

|   value |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|--------:|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
|  -5.000 |         53 |          1.000 |        1.000 |            0.486 |         nan |                 nan |              nan |   51.369 |      23.671 |         0.472 |         0.509 |          37.225 |             0.292 |                0.714 |            nan |          nan |             nan |
|   0.000 |         42 |          1.000 |        1.000 |            0.519 |         nan |                 nan |              nan |   23.939 |       4.943 |         0.786 |         0.810 |          18.879 |             0.105 |                0.878 |            nan |          nan |             nan |
|   5.000 |         37 |          1.000 |        1.000 |            0.638 |         nan |                 nan |              nan |   15.067 |       5.015 |         0.919 |         0.919 |          12.438 |             0.065 |                0.935 |            nan |          nan |             nan |
|  10.000 |        243 |          0.720 |        0.720 |            0.921 |         nan |                 nan |              nan |   51.492 |       9.012 |         0.514 |         0.520 |          40.679 |             0.224 |                0.777 |            nan |          nan |             nan |
|  20.000 |         32 |          1.000 |        1.000 |            0.970 |         nan |                 nan |              nan |    4.233 |       3.823 |         1.000 |         1.000 |           4.233 |             0.000 |                1.000 |            nan |          nan |             nan |
| inf     |        497 |          0.797 |        0.797 |            0.975 |         nan |                 nan |              nan |   35.112 |       6.450 |         0.707 |         0.707 |          24.080 |             0.174 |                0.826 |            nan |          nan |             nan |

## bg_type

| value      |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:-----------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| ambience   |         88 |          0.773 |        0.773 |            0.791 |         nan |                 nan |              nan |   30.677 |       6.505 |         0.706 |         0.706 |          25.420 |             0.091 |                0.909 |            nan |          nan |             nan |
| crowd      |        124 |          0.790 |        0.790 |            0.748 |         nan |                 nan |              nan |   34.312 |       5.525 |         0.663 |         0.684 |          27.602 |             0.127 |                0.875 |            nan |          nan |             nan |
| interferer |         94 |          0.872 |        0.872 |            0.739 |         nan |                 nan |              nan |   58.283 |      39.545 |         0.451 |         0.476 |          40.388 |             0.342 |                0.661 |            nan |          nan |             nan |
| music      |        101 |          0.901 |        0.901 |            0.636 |         nan |                 nan |              nan |   35.210 |       5.889 |         0.703 |         0.703 |          30.055 |             0.150 |                0.848 |            nan |          nan |             nan |
| none       |        497 |          0.797 |        0.797 |            0.975 |         nan |                 nan |              nan |   35.112 |       6.450 |         0.707 |         0.707 |          24.080 |             0.174 |                0.826 |            nan |          nan |             nan |

## n_events

|   value |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|--------:|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
|       1 |        400 |          1.000 |        1.000 |            0.746 |         nan |                 nan |              nan |   14.293 |       4.897 |         0.895 |         0.902 |          11.218 |             0.061 |                0.936 |            nan |          nan |             nan |
|       2 |        192 |          0.750 |        0.750 |            0.960 |         nan |                 nan |              nan |   57.724 |      48.281 |         0.486 |         0.486 |          41.675 |             0.263 |                0.727 |            nan |          nan |             nan |
|       3 |        312 |          0.612 |        0.612 |            1.000 |         nan |                 nan |              nan |   69.670 |      62.587 |         0.346 |         0.351 |          49.883 |             0.367 |                0.633 |            nan |          nan |             nan |

## dist_bin

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| far     |        317 |          0.804 |          nan |              nan |         nan |                 nan |              nan |   49.292 |       7.154 |         0.569 |         0.576 |          34.177 |             0.250 |                0.749 |            nan |          nan |             nan |
| mid     |        293 |          0.795 |          nan |              nan |         nan |                 nan |              nan |   31.823 |       6.448 |         0.704 |         0.712 |          24.299 |             0.155 |                0.844 |            nan |          nan |             nan |
| near    |        294 |          0.840 |          nan |              nan |         nan |                 nan |              nan |   29.765 |       5.715 |         0.749 |         0.749 |          22.831 |             0.124 |                0.874 |            nan |          nan |             nan |

## cls

| value      |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:-----------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| Alarm      |         66 |          0.879 |          nan |              nan |         nan |                 nan |              nan |   34.218 |       6.744 |         0.690 |         0.690 |          26.913 |             0.130 |                0.873 |            nan |          nan |             nan |
| Dog        |         63 |          0.810 |          nan |              nan |         nan |                 nan |              nan |   31.097 |       6.190 |         0.706 |         0.706 |          24.662 |             0.152 |                0.850 |            nan |          nan |             nan |
| Door       |         60 |          0.933 |          nan |              nan |         nan |                 nan |              nan |   30.206 |       6.243 |         0.786 |         0.786 |          16.271 |             0.170 |                0.826 |            nan |          nan |             nan |
| Explosion  |         69 |          0.812 |          nan |              nan |         nan |                 nan |              nan |   35.897 |       5.609 |         0.732 |         0.750 |          29.491 |             0.180 |                0.838 |            nan |          nan |             nan |
| Fire       |         70 |          0.829 |          nan |              nan |         nan |                 nan |              nan |   46.921 |       7.019 |         0.552 |         0.552 |          38.091 |             0.260 |                0.737 |            nan |          nan |             nan |
| Footstep   |         72 |          0.819 |          nan |              nan |         nan |                 nan |              nan |   45.770 |       6.916 |         0.542 |         0.559 |          31.640 |             0.208 |                0.792 |            nan |          nan |             nan |
| GlassBreak |         70 |          0.871 |          nan |              nan |         nan |                 nan |              nan |   37.289 |       6.759 |         0.689 |         0.705 |          26.336 |             0.250 |                0.752 |            nan |          nan |             nan |
| Gunshot    |         69 |          0.797 |          nan |              nan |         nan |                 nan |              nan |   30.880 |       5.889 |         0.727 |         0.727 |          26.698 |             0.091 |                0.912 |            nan |          nan |             nan |
| Impact     |         68 |          0.662 |          nan |              nan |         nan |                 nan |              nan |   48.108 |       6.605 |         0.578 |         0.578 |          34.125 |             0.231 |                0.775 |            nan |          nan |             nan |
| Item       |         53 |          0.868 |          nan |              nan |         nan |                 nan |              nan |   34.574 |       6.231 |         0.674 |         0.674 |          21.801 |             0.135 |                0.877 |            nan |          nan |             nan |
| Reload     |         55 |          0.855 |          nan |              nan |         nan |                 nan |              nan |   34.842 |       6.824 |         0.681 |         0.681 |          28.074 |             0.122 |                0.877 |            nan |          nan |             nan |
| Throwable  |         59 |          0.831 |          nan |              nan |         nan |                 nan |              nan |   42.705 |       5.303 |         0.653 |         0.673 |          31.790 |             0.184 |                0.810 |            nan |          nan |             nan |
| Vehicle    |         68 |          0.794 |          nan |              nan |         nan |                 nan |              nan |   40.053 |       6.983 |         0.630 |         0.630 |          25.725 |             0.200 |                0.799 |            nan |          nan |             nan |
| Voice      |         62 |          0.645 |          nan |              nan |         nan |                 nan |              nan |   25.522 |       5.388 |         0.800 |         0.800 |          16.971 |             0.143 |                0.854 |            nan |          nan |             nan |

## az_region

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| back    |        223 |          0.852 |          nan |              nan |         nan |                 nan |              nan |   40.316 |       7.065 |         0.632 |         0.632 |          25.178 |             0.200 |              nan     |            nan |          nan |             nan |
| front   |        226 |          0.814 |          nan |              nan |         nan |                 nan |              nan |   33.333 |       4.013 |         0.701 |         0.707 |          21.373 |             0.152 |              nan     |            nan |          nan |             nan |
| side    |        455 |          0.793 |          nan |              nan |         nan |                 nan |              nan |   37.515 |       6.470 |         0.679 |         0.687 |          31.301 |             0.179 |                0.821 |            nan |          nan |             nan |
