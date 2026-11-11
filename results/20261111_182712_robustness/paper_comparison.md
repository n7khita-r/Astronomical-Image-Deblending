# Injection test over many cutouts: ours vs DRUID paper Sec. 4.3

  method                                                                 quantity                     ours                                                paper
     all                                                                     runs 9 cutouts x 3 seeds = 27                                               1 tile
     all                                                           injected stars                    19710                                               55 000
   DRUID              completeness at mag 25 (pooled, 16-84% bootstrap over runs)  80% [78%, 82%] (n=3085)                                                  83%
   DRUID completeness at mag 25, spread between cutouts (min-max of cutout means)                50% - 85%                                                    -
   DRUID                                        completeness at mag 24.5 (pooled)  89% [89%, 90%] (n=3301)                                                    -
   DRUID               median measured - input mag, input < 23 (median over runs)                   -0.004                       tight linear relation (Fig. 5)
   DRUID            median measured - input mag, input >= 24.5 (median over runs)                   -0.184 negative: faint sources measured too bright (Fig. 7)
ProFound              completeness at mag 25 (pooled, 16-84% bootstrap over runs)  54% [52%, 56%] (n=3085)                                                  28%
ProFound completeness at mag 25, spread between cutouts (min-max of cutout means)                31% - 64%                                                    -
ProFound                                        completeness at mag 24.5 (pooled)  90% [89%, 91%] (n=3301)                                                  90%
ProFound               median measured - input mag, input < 23 (median over runs)                   +0.006                                                    -
ProFound            median measured - input mag, input >= 24.5 (median over runs)                   -0.053                                                    -
