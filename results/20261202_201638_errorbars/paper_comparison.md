# Completeness with cutout-level bootstrap (20261111_182712_robustness)

Resamples the 9 cutouts (not the 27 runs): seeds in one cutout share its sky, so they are not independent. Paper: DRUID 83% at mag 25; ProFound 28% at 25, 90% at 24.5.

  method                 window completeness 16-84% (cutouts)  95% (cutouts) cutouts min / median / max  n stars
   DRUID   mag 25 (24.75-25.25)        80.0%   [76.5%, 83.5%] [72.3%, 84.3%]            50% / 84% / 85%     3085
   DRUID mag 24.5 (24.25-24.75)        89.5%   [88.0%, 91.1%] [86.2%, 92.0%]            79% / 90% / 94%     3301
ProFound   mag 25 (24.75-25.25)        54.1%   [51.2%, 56.9%] [47.5%, 58.8%]            31% / 54% / 64%     3085
ProFound mag 24.5 (24.25-24.75)        90.1%   [89.0%, 91.3%] [87.6%, 92.1%]            82% / 90% / 94%     3301
