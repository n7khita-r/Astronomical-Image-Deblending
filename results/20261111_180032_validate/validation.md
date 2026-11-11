# Validation on synthetic data

35 of 35 checks pass.

      group                                                                       check                                    ours                  expected result
 estimators                                                       RMS vs numpy mean/std                       16.0094 / 42.0354         16.0094 / 42.0354   PASS
 estimators                           MAD vs scipy median_abs_deviation(scale='normal')                                  2.0549                    2.0549   PASS
 estimators                      sigma-clip vs astropy sigma_clipped_stats (mean / std)                        10.0135 / 1.9608          10.0135 / 1.9608   PASS
 estimators                           sigma-clip ignores 2% bright pixels (true 10 / 2)                          10.013 / 1.961                    10 / 2   PASS
    kernels                   circular Gaussian vs scipy gaussian_filter (max abs diff)                                 6.9e-18                    < 2e-4   PASS
    kernels                   elliptical beam orientation (PA 0 along y, PA 90 along x)                                      ok                        ok   PASS
    kernels                                  rendered point source keeps its total flux                                500.0000                       500   PASS
persistence             cripser: one finite pair, birth -6 at (row 4, col 11), death -2 1 pair(s): [-6.0] / [-2.0] at [(4, 11)] 1: [-6] / [-2] at (4, 11)   PASS
persistence                  cripser: diagonal neighbours are separate (4-connectivity)                            2 components                         2   PASS
 background                 field: 90th percentile |background error| (noise sigma = 1)                                   0.280                       < 1   PASS
 background                                                field: median noise estimate                                   1.082                 1 +/- 0.2   PASS
 background              gradient: 90th percentile |background error| (noise sigma = 1)                                   0.564                       < 1   PASS
 background                                             gradient: median noise estimate                                   1.123                 1 +/- 0.2   PASS
     scenes    single: hierarchy consistent (parents contain children, links symmetric)                              0 problems                         0   PASS
     scenes                                                             single: islands                                       1                         1   PASS
     scenes                                    single: sources found / matched to truth                                   1 / 1                     1 / 1   PASS
     scenes                                        single: max peak position error (px)                                    0.50                    <= 1.5   PASS
     scenes separated: hierarchy consistent (parents contain children, links symmetric)                              0 problems                         0   PASS
     scenes                                                          separated: islands                                       2                         2   PASS
     scenes                                 separated: sources found / matched to truth                                   2 / 2                     2 / 2   PASS
     scenes                                     separated: max peak position error (px)                                    0.00                    <= 1.5   PASS
     scenes      pair: hierarchy consistent (parents contain children, links symmetric)                              0 problems                         0   PASS
     scenes                                                               pair: islands                                       1                         1   PASS
     scenes                                      pair: sources found / matched to truth                                   2 / 2                     2 / 2   PASS
     scenes                                          pair: max peak position error (px)                                    0.54                    <= 1.5   PASS
     scenes    nested: hierarchy consistent (parents contain children, links symmetric)                              0 problems                         0   PASS
     scenes                                                             nested: islands                                       1                         1   PASS
     scenes                                    nested: sources found / matched to truth                                   3 / 3                     3 / 3   PASS
     scenes                                        nested: max peak position error (px)                                    1.00                    <= 1.5   PASS
     scenes     field: hierarchy consistent (parents contain children, links symmetric)                              0 problems                         0   PASS
     scenes                          field: recovered bright (>10 sigma) isolated stars                            15/15 (100%)                    >= 90%   PASS
     scenes           field: median measured / true flux, those stars (Eq. 5 corrected)                                   1.008                1 +/- 0.05   PASS
     scenes  gradient: hierarchy consistent (parents contain children, links symmetric)                              0 problems                         0   PASS
     scenes                       gradient: recovered bright (>10 sigma) isolated stars                            15/15 (100%)                    >= 90%   PASS
     scenes        gradient: median measured / true flux, those stars (Eq. 5 corrected)                                   0.990                1 +/- 0.05   PASS
