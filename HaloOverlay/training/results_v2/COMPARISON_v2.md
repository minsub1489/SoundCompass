# Model comparison v2 (fixed test environment)

.venv/Scripts/python compare_v2.py        -> results_v2/COMPARISON_v2.md (+ .csv)

Sets: data_test2_binaural / _sadie / _pan = the same 960 scenes from held-out human-labelled recordings,
rendered with Steam Audio's default HRTF, the SADIE H12 HRTF, and stereo amplitude panning; data = the original
92-recording game-asset set; pubg_bgg = real PUBG gunshot recordings (every event is a Gunshot, so pubg_gunshot_recall
is one-class recall, not accuracy over 16 classes). Direction is scored on single-event scenes. front_back_bal = mean of
front- and rear-truth hemisphere accuracy (0.5 = always one hemisphere). recall_cap_multi = the recall a model can reach
with the number of outputs it gives (1/n_events for a one-output model).

## Sound class (accuracy)

| model                                    |   hrtf_cls_single |   hrtf_cls_all |   hrtf_f1 |   sadie_cls_single |   pan_cls_single |   hrtf_cls_matched_multi |   asset92_cls_single |   asset92_cls_all |   pubg_gunshot_recall |
|:-----------------------------------------|------------------:|---------------:|----------:|-------------------:|-----------------:|-------------------------:|---------------------:|------------------:|----------------------:|
| CLAP larger_general + trained head       |             0.647 |          0.426 |     0.454 |              0.637 |            0.619 |                    0.458 |                0.760 |             0.478 |                 0.831 |
| EfficientAT mn10 + trained head          |             0.550 |          0.384 |     0.403 |              0.516 |            0.537 |                    0.418 |                0.645 |             0.446 |                 0.752 |
| CLAP larger_general (zero-shot)          |             0.416 |          0.248 |     0.274 |              0.416 |            0.416 |                    0.425 |                0.540 |             0.270 |                 0.835 |
| CLAP htsat-unfused (zero-shot)           |             0.397 |          0.239 |     0.267 |              0.391 |            0.400 |                    0.391 |                0.405 |             0.254 |                 0.690 |
| EAT-base (AS2M)                          |             0.391 |          0.246 |     0.280 |              0.362 |            0.378 |                    0.453 |                0.395 |             0.252 |                 0.724 |
| PANNs CNN14                              |             0.341 |          0.218 |     0.239 |              0.316 |            0.322 |                    0.412 |                0.420 |             0.271 |                 0.596 |
| DSpAST stage3                            |             0.338 |          0.214 |     0.216 |              0.350 |            0.394 |                    0.384 |                0.475 |             0.310 |                 0.275 |
| Spatial-AST                              |             0.331 |          0.204 |     0.198 |              0.356 |            0.409 |                    0.378 |                0.475 |             0.270 |                 0.289 |
| EfficientAT mn40_as_ext                  |             0.322 |          0.222 |     0.235 |              0.325 |            0.312 |                    0.416 |                0.445 |             0.269 |                 0.538 |
| EfficientAT mn10_as                      |             0.316 |          0.202 |     0.218 |              0.322 |            0.319 |                    0.369 |                0.375 |             0.239 |                 0.369 |
| AST (AudioSet 0.459)                     |             0.303 |          0.195 |     0.209 |              0.291 |            0.303 |                    0.375 |                0.385 |             0.241 |                 0.642 |
| YAMNet                                   |             0.300 |          0.193 |     0.203 |              0.259 |            0.263 |                    0.366 |                0.330 |             0.212 |                 0.307 |
| PANNs MobileNetV1                        |             0.291 |          0.188 |     0.179 |              0.269 |            0.269 |                    0.384 |                0.365 |             0.236 |                 0.513 |
| EfficientAT mn04_as                      |             0.291 |          0.196 |     0.204 |              0.263 |            0.253 |                    0.353 |                0.310 |             0.200 |                 0.156 |
| PSELDNets EINV2-HTSAT                    |             0.250 |          0.153 |     0.212 |              0.250 |            0.237 |                    0.269 |                0.305 |             0.173 |                 0.283 |
| PSELDNets EINV2-HTSAT-AGG1               |             0.184 |          0.112 |     0.147 |              0.178 |            0.175 |                    0.194 |                0.180 |             0.113 |                 0.261 |
| DCASE2025 stereo SELD baseline           |             0.119 |          0.084 |     0.069 |              0.122 |            0.103 |                    0.100 |                0.205 |             0.125 |                 0.000 |
| PSELDNets mACCDOA-CNN14-Conformer        |             0.109 |          0.063 |     0.072 |              0.119 |            0.147 |                    0.118 |                0.090 |             0.046 |                 0.001 |
| PSELDNets mACCDOA-HTSAT                  |             0.103 |          0.085 |     0.078 |              0.091 |            0.069 |                    0.177 |                0.100 |             0.061 |                 0.003 |
| PSELDNets ACCDOA-HTSAT                   |             0.097 |          0.081 |     0.068 |              0.116 |            0.094 |                    0.175 |                0.140 |             0.084 |                 0.128 |
| EIN-SELD EINV2 (scaler from eval chunks) |             0.081 |          0.073 |     0.055 |              0.075 |            0.041 |                    0.168 |                0.055 |             0.071 |                 0.000 |
| PSELDNets mACCDOA-PaSST                  |             0.053 |          0.041 |     0.049 |              0.062 |            0.056 |                    0.075 |                0.085 |             0.041 |                 0.014 |

## Direction (front-folded azimuth error, degrees; single-event scenes unless noted)

| model                                    |   hrtf_az_fold_single |   sadie_az_fold_single |   pan_az_fold_single |   asset92_az_fold_single |   hrtf_front_back |   hrtf_front_back_bal |   hrtf_az_fold_multi |   hrtf_recall_multi |   hrtf_recall_cap_multi |   pubg_enemy_az_fold |
|:-----------------------------------------|----------------------:|-----------------------:|---------------------:|-------------------------:|------------------:|----------------------:|---------------------:|--------------------:|------------------------:|---------------------:|
| gcc_phat_ild                             |                11.571 |                 23.864 |                0.003 |                   12.349 |             0.515 |                 0.500 |               44.368 |               0.396 |                   0.396 |               43.598 |
| DSpAST stage3                            |                21.763 |                 27.656 |               30.787 |                   21.329 |             0.477 |                 0.522 |               37.346 |               0.396 |                   0.396 |               51.758 |
| DCASE2025 stereo SELD baseline           |                28.290 |                 27.469 |               25.600 |                   26.556 |             0.515 |                 0.500 |               43.979 |               0.677 |                   0.677 |               53.842 |
| PSELDNets mACCDOA-HTSAT                  |                32.993 |                 28.365 |               19.792 |                   32.639 |             0.515 |                 0.500 |               39.382 |               0.419 |                   0.419 |               49.555 |
| PSELDNets ACCDOA-HTSAT                   |                33.915 |                 28.492 |               16.684 |                   34.970 |             0.512 |                 0.504 |               39.074 |               0.396 |                   0.396 |               49.329 |
| PSELDNets EINV2-HTSAT                    |                34.432 |                 28.988 |               15.604 |                   33.731 |             0.512 |                 0.504 |               39.733 |               0.396 |                   0.396 |               51.009 |
| PSELDNets mACCDOA-PaSST                  |                38.178 |                 37.844 |               39.179 |                   36.955 |             0.523 |                 0.485 |               54.825 |               0.396 |                   0.396 |               69.986 |
| EIN-SELD EINV2 (scaler from eval chunks) |                39.823 |                 34.974 |               32.121 |                   39.106 |             0.481 |                 0.504 |               39.169 |               0.419 |                   0.419 |               63.399 |
| PSELDNets mACCDOA-CNN14-Conformer        |                40.599 |                 36.169 |               36.920 |                   37.404 |             0.458 |                 0.535 |               46.545 |               0.398 |                   0.398 |               71.882 |
| PSELDNets EINV2-HTSAT-AGG1               |                41.546 |                 33.487 |               15.845 |                   41.500 |             0.515 |                 0.500 |               42.346 |               0.396 |                   0.396 |               48.924 |
| Spatial-AST                              |                42.940 |                 42.477 |               34.508 |                   40.179 |             0.488 |                 0.508 |               39.689 |               0.396 |                   0.396 |               52.450 |

## Distance (non-dry scenes)

| model                          |   hrtf_dist_rho |   hrtf_dist_bin |   pubg_dist_rho |
|:-------------------------------|----------------:|----------------:|----------------:|
| DCASE2025 stereo SELD baseline |          -0.138 |           0.337 |          -0.326 |
| DSpAST stage3                  |           0.089 |           0.351 |           0.049 |
| gcc_phat_ild                   |           0.587 |           0.501 |           0.096 |
| Spatial-AST                    |          -0.008 |           0.349 |          -0.216 |
