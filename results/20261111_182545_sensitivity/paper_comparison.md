# Sensitivity of the injection test to one setting at a time

3 cutouts x 1 seed(s) per setting. Paper: 83% at mag 25.

                               setting  completeness_25   p16   p84  n_25  completeness_24.5  completeness_all  dmag_faint
                baseline (config.yaml)            0.700 0.591 0.809   320              0.855             0.798      -0.188
           lifetime_limit_fraction 1.5            0.775 0.713 0.835   320              0.909             0.857      -0.195
           lifetime_limit_fraction 2.5            0.609 0.457 0.754   320              0.828             0.746      -0.170
                      smooth_sigma 1.0            0.747 0.667 0.815   320              0.904             0.823      -0.249
                      smooth_sigma 2.0            0.638 0.506 0.766   320              0.818             0.765      -0.152
               detection_threshold 2.5            0.700 0.591 0.809   320              0.855             0.798      -0.188
                            min_area 5            0.700 0.591 0.809   320              0.855             0.798      -0.188
                   match_radius 2.0 px            0.662 0.569 0.752   320              0.842             0.786      -0.177
                   match_radius 3.0 px            0.725 0.615 0.834   320              0.860             0.805      -0.195
first_destruction_correction brightest            0.700 0.591 0.809   320              0.855             0.797      -0.188
