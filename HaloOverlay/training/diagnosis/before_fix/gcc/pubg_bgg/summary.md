# gcc_phat_ild

chunk 1.00 s, 2132 chunks: 5.03 ms/chunk mean, 6.75 ms p95, VRAM peak n/a (no CUDA model)

Angles in degrees, distance in metres. NaN = the adapter does not output that quantity.

## overall

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| all     |       2132 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |   45.997 |       0.500 |         0.618 |         0.624 |          22.065 |             0.184 |                0.502 |            nan |          nan |             nan |

## condition

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| enemy   |       1119 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |   85.585 |      90.008 |         0.310 |         0.314 |          39.987 |             0.518 |                0.502 |            nan |          nan |             nan |
| own_gun |       1013 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |    2.267 |       0.176 |         0.959 |         0.967 |           2.267 |             0.000 |              nan     |            nan |          nan |             nan |

## acoustics

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| pubg    |       2132 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |   45.997 |       0.500 |         0.618 |         0.624 |          22.065 |             0.184 |                0.502 |            nan |          nan |             nan |

## snr_db

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| game    |       2132 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |   45.997 |       0.500 |         0.618 |         0.624 |          22.065 |             0.184 |                0.502 |            nan |          nan |             nan |

## bg_type

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| game    |       2132 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |   45.997 |       0.500 |         0.618 |         0.624 |          22.065 |             0.184 |                0.502 |            nan |          nan |             nan |

## n_events

|   value |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|--------:|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
|       1 |       2132 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |   45.997 |       0.500 |         0.618 |         0.624 |          22.065 |             0.184 |                0.502 |            nan |          nan |             nan |

## dist_bin

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| far     |       1119 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |   85.585 |      90.008 |         0.310 |         0.314 |          39.987 |             0.518 |                0.502 |            nan |          nan |             nan |
| near    |       1013 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |    2.267 |       0.176 |         0.959 |         0.967 |           2.267 |             0.000 |              nan     |            nan |          nan |             nan |

## cls

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| Gunshot |       2132 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |   45.997 |       0.500 |         0.618 |         0.624 |          22.065 |             0.184 |                0.502 |            nan |          nan |             nan |

## az_region

| value   |   n_events |   event_recall |   recall_cap |   pred_precision |   class_acc |   class_acc_matched |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   front_back_bal_acc |   dist_bin_acc |   dist_mae_m |   dist_spearman |
|:--------|-----------:|---------------:|-------------:|-----------------:|------------:|--------------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------------:|---------------:|-------------:|----------------:|
| back    |        289 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |  178.277 |     179.630 |         0.000 |         0.000 |           1.723 |             0.997 |                  nan |            nan |          nan |             nan |
| front   |       1280 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |    2.216 |       0.167 |         0.964 |         0.972 |           2.216 |             0.000 |                  nan |            nan |          nan |             nan |
| side    |        563 |          1.000 |        1.000 |            1.000 |         nan |                 nan |              nan |   77.634 |      90.005 |         0.149 |         0.155 |          77.634 |           nan     |                  nan |            nan |          nan |             nan |
