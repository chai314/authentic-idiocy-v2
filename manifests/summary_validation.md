## Validation split, all rows

7000 images

| generator   |    n | formats   |   w_med |   h_med |   bytes_per_px_med |
|:------------|-----:|:----------|--------:|--------:|-------------------:|
| ADM         |  500 | PNG 500   |     256 |     256 |              1.855 |
| BigGAN      |  500 | PNG 500   |     128 |     128 |              1.827 |
| GLIDE       |  500 | PNG 500   |     256 |     256 |              1.176 |
| Midjourney  |  500 | PNG 500   |    1024 |    1024 |              1.189 |
| Real        | 3500 | JPEG 3500 |     500 |     375 |              0.654 |
| SD15        |  500 | PNG 500   |     512 |     512 |              1.721 |
| VQDM        |  500 | PNG 500   |     256 |     256 |              1.722 |
| Wukong      |  500 | PNG 500   |     512 |     512 |              1.774 |

## Manifest

5000 images

| generator   |    n | formats   |   w_med |   h_med |   bytes_per_px_med |
|:------------|-----:|:----------|--------:|--------:|-------------------:|
| ADM         |  300 | PNG 300   |     256 |     256 |              1.834 |
| BigGAN      |  300 | PNG 300   |     128 |     128 |              1.798 |
| GLIDE       |  300 | PNG 300   |     256 |     256 |              1.181 |
| Midjourney  |  300 | PNG 300   |    1024 |    1024 |              1.182 |
| Real        | 2900 | JPEG 2900 |     500 |     375 |              0.658 |
| SD15        |  300 | PNG 300   |     512 |     512 |              1.755 |
| VQDM        |  300 | PNG 300   |     256 |     256 |              1.718 |
| Wukong      |  300 | PNG 300   |     512 |     512 |              1.775 |

| generator   |   calib |   dev |   test |
|:------------|--------:|------:|-------:|
| ADM         |       0 |    50 |    250 |
| BigGAN      |       0 |    50 |    250 |
| GLIDE       |       0 |    50 |    250 |
| Midjourney  |       0 |    50 |    250 |
| Real        |     500 |   400 |   2000 |
| SD15        |       0 |    50 |    250 |
| VQDM        |       0 |    50 |    250 |
| Wukong      |       0 |    50 |    250 |

Exact duplicates (sha1) dropped: 0
