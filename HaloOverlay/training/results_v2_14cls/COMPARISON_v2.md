# Model comparison v2 (fixed test environment)

.venv/Scripts/python compare_v2.py        -> results_v2/COMPARISON_v2.md (+ .csv)

Sets: data_test2_binaural / _sadie / _pan = the same 840 scenes from held-out human-labelled recordings,
rendered with Steam Audio's default HRTF, the SADIE H12 HRTF, and stereo amplitude panning; data = the original
92-recording game-asset set; pubg_bgg = real PUBG gunshot recordings. Direction is scored on single-event scenes.

## Sound class (accuracy)

| model                                    |   hrtf_cls_single |   hrtf_cls_all |   hrtf_f1 |   sadie_cls_single |   pan_cls_single |   asset92_cls_single |   asset92_cls_all |   pubg_gunshot |
|:-----------------------------------------|------------------:|---------------:|----------:|-------------------:|-----------------:|---------------------:|------------------:|---------------:|
| CLAP larger_general + trained head       |             0.661 |          0.429 |     0.463 |              0.636 |            0.643 |                0.765 |             0.483 |          0.865 |
| EfficientAT mn10 + trained head          |             0.600 |          0.402 |     0.433 |              0.604 |            0.611 |                0.605 |             0.423 |          0.740 |
| CLAP larger_general (zero-shot)          |             0.443 |          0.251 |     0.280 |              0.421 |            0.432 |                0.610 |             0.316 |          0.865 |
| EfficientAT mn40_as_ext                  |             0.404 |          0.241 |     0.258 |              0.393 |            0.379 |                0.445 |             0.271 |          0.540 |
| EAT-base (AS2M)                          |             0.404 |          0.268 |     0.305 |              0.393 |            0.404 |                0.400 |             0.256 |          0.724 |
| DSpAST stage3                            |             0.396 |          0.241 |     0.259 |              0.400 |            0.411 |                0.475 |             0.313 |          0.275 |
| CLAP htsat-unfused (zero-shot)           |             0.371 |          0.248 |     0.270 |              0.343 |            0.350 |                0.450 |             0.285 |          0.700 |
| Spatial-AST                              |             0.350 |          0.211 |     0.217 |              0.364 |            0.432 |                0.475 |             0.270 |          0.289 |
| AST (AudioSet 0.459)                     |             0.346 |          0.208 |     0.231 |              0.307 |            0.325 |                0.395 |             0.244 |          0.642 |
| EfficientAT mn10_as                      |             0.332 |          0.202 |     0.220 |              0.336 |            0.332 |                0.375 |             0.241 |          0.369 |
| EfficientAT mn04_as                      |             0.329 |          0.200 |     0.208 |              0.311 |            0.293 |                0.310 |             0.201 |          0.156 |
| YAMNet                                   |             0.325 |          0.202 |     0.214 |              0.289 |            0.286 |                0.340 |             0.215 |          0.307 |
| PANNs CNN14                              |             0.314 |          0.208 |     0.226 |              0.307 |            0.304 |                0.435 |             0.274 |          0.596 |
| PSELDNets EINV2-HTSAT                    |             0.311 |          0.176 |     0.249 |              0.325 |            0.286 |                0.305 |             0.173 |          0.283 |
| PANNs MobileNetV1                        |             0.289 |          0.196 |     0.196 |              0.286 |            0.271 |                0.375 |             0.240 |          0.513 |
| PSELDNets EINV2-HTSAT-AGG1               |             0.232 |          0.134 |     0.187 |              0.211 |            0.200 |                0.180 |             0.113 |          0.261 |
| PSELDNets ACCDOA-HTSAT                   |             0.129 |          0.085 |     0.083 |              0.104 |            0.100 |                0.140 |             0.085 |          0.128 |
| PSELDNets mACCDOA-CNN14-Conformer        |             0.125 |          0.073 |     0.087 |              0.118 |            0.164 |                0.090 |             0.046 |          0.001 |
| DCASE2025 stereo SELD baseline           |             0.118 |          0.083 |     0.079 |              0.125 |            0.129 |                0.205 |             0.125 |          0.000 |
| PSELDNets mACCDOA-HTSAT                  |             0.096 |          0.079 |     0.077 |              0.093 |            0.096 |                0.100 |             0.062 |          0.003 |
| EIN-SELD EINV2 (scaler from eval chunks) |             0.082 |          0.089 |     0.073 |              0.057 |            0.050 |                0.055 |             0.071 |          0.000 |
| PSELDNets mACCDOA-PaSST                  |             0.054 |          0.040 |     0.050 |              0.061 |            0.029 |                0.085 |             0.041 |          0.014 |

## Direction (front-folded azimuth error, degrees; single-event scenes unless noted)

| model                                    |   hrtf_az_fold_single |   sadie_az_fold_single |   pan_az_fold_single |   asset92_az_fold_single |   hrtf_front_back |   hrtf_az_fold_multi |   hrtf_recall_multi |   pubg_enemy_az_fold |
|:-----------------------------------------|----------------------:|-----------------------:|---------------------:|-------------------------:|------------------:|---------------------:|--------------------:|---------------------:|
| gcc_phat_ild                             |                11.192 |                 24.674 |               44.667 |                   12.248 |             0.522 |               44.466 |               0.393 |               39.987 |
| DSpAST stage3                            |                21.450 |                 27.614 |               30.361 |                   21.329 |             0.469 |               38.349 |               0.393 |               51.758 |
| DCASE2025 stereo SELD baseline           |                26.722 |                 25.411 |               23.202 |                   26.556 |             0.526 |               43.579 |               0.678 |               53.842 |
| PSELDNets mACCDOA-HTSAT                  |                32.429 |                 29.052 |               19.395 |                   32.639 |             0.518 |               39.359 |               0.426 |               49.555 |
| PSELDNets ACCDOA-HTSAT                   |                32.969 |                 27.377 |               16.171 |                   34.970 |             0.522 |               40.404 |               0.393 |               49.329 |
| PSELDNets EINV2-HTSAT                    |                33.824 |                 28.620 |               15.500 |                   33.731 |             0.522 |               36.862 |               0.395 |               51.009 |
| EIN-SELD EINV2 (scaler from eval chunks) |                35.123 |                 32.574 |               31.621 |                   39.106 |             0.482 |               41.600 |               0.423 |               63.399 |
| PSELDNets mACCDOA-PaSST                  |                38.500 |                 38.434 |               39.912 |                   36.955 |             0.487 |               55.776 |               0.393 |               69.986 |
| PSELDNets mACCDOA-CNN14-Conformer        |                39.602 |                 38.021 |               37.517 |                   37.404 |             0.443 |               48.143 |               0.395 |               71.882 |
| Spatial-AST                              |                40.002 |                 40.875 |               33.799 |                   40.179 |             0.509 |               37.482 |               0.393 |               52.450 |
| PSELDNets EINV2-HTSAT-AGG1               |                41.105 |                 33.124 |               15.639 |                   41.500 |             0.522 |               43.882 |               0.393 |               48.924 |

## Distance (non-dry scenes)

| model                          |   hrtf_dist_rho |   hrtf_dist_bin |   pubg_dist_rho |
|:-------------------------------|----------------:|----------------:|----------------:|
| DCASE2025 stereo SELD baseline |          -0.138 |           0.323 |          -0.326 |
| DSpAST stage3                  |           0.108 |           0.330 |           0.049 |
| Spatial-AST                    |           0.044 |           0.330 |          -0.216 |
