# False detections: DRUID on the inverted image

9 cutouts of 2000x2000 px (400 arcmin^2 in total). Every detection in the inverted image is false, since real sources are positive. The paper does not report false detections.

                    setting  detections  false_detections  false_rate  false_per_arcmin2
     baseline (config.yaml)       11722               389      0.0332              0.972
lifetime_limit_fraction 1.5       20205              9304      0.4605             23.260
lifetime_limit_fraction 2.5        8868                48      0.0054              0.120
           smooth_sigma 1.0       11585               642      0.0554              1.605
           smooth_sigma 2.0       11143               299      0.0268              0.747
