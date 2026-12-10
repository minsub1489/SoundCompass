# EfficientAT mn10_as

chunk 1.00 s, 2132 chunks: 7.19 ms/chunk mean, 9.24 ms p95, VRAM peak 41 MB

Angles in degrees, distance in metres. NaN = the adapter does not output that quantity.

## overall

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| all     |       2132 |          1.000 |            1.000 |       0.369 |            0.041 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## condition

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| enemy   |       1119 |          1.000 |            1.000 |       0.206 |            0.031 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |
| own_gun |       1013 |          1.000 |            1.000 |       0.549 |            0.059 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## acoustics

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| pubg    |       2132 |          1.000 |            1.000 |       0.369 |            0.041 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## snr_db

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| game    |       2132 |          1.000 |            1.000 |       0.369 |            0.041 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## bg_type

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| game    |       2132 |          1.000 |            1.000 |       0.369 |            0.041 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## n_events

|   value |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|--------:|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
|       1 |       2132 |          1.000 |            1.000 |       0.369 |            0.041 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## dist_bin

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| far     |       1119 |          1.000 |            1.000 |       0.206 |            0.031 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |
| near    |       1013 |          1.000 |            1.000 |       0.549 |            0.059 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## cls

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| Gunshot |       2132 |          1.000 |            1.000 |       0.369 |            0.041 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## az_region

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| back    |        289 |          1.000 |            1.000 |       0.215 |            0.039 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |
| front   |       1280 |          1.000 |            1.000 |       0.494 |            0.055 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |
| side    |        563 |          1.000 |            1.000 |       0.165 |            0.026 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |
