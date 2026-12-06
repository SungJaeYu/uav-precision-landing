# Aerial Grass Rock

The original diffuse and normal maps are unmodified 2048 × 2048 exports of Rob Tuytel's
[Aerial Grass Rock](https://polyhaven.com/a/aerial_grass_rock) from Poly Haven.
Both maps are dedicated to the public domain under
[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).
See also the [Poly Haven asset license](https://polyhaven.com/license).

| Map | Poly Haven download | SHA-256 |
| --- | --- | --- |
| Diffuse | [JPEG, 2K](https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/aerial_grass_rock/aerial_grass_rock_diff_2k.jpg) | `1a2ddfa4652adbe00447b940c40019d46f4b88245bc1b341cdf622c2110b7bc5` |
| Tangent-space normal (GL) | [JPEG, 2K](https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/aerial_grass_rock/aerial_grass_rock_nor_gl_2k.jpg) | `c6aa14b042ce243f93a6ca807f46a085711c23ad316b104578e92df7770ee285` |

The asset page lists a width of 15 m. The square maps repeat every 15 m
along each axis of the 20 m ground visual.

`aerial_grass_rock_snow_diff_2k.jpg` is a 2048 × 2048 derivative of the original
diffuse export. It adds a tileable partial snow cover and retains the original
field normal map. Its SHA-256 is
`7c9d7287d52a20a0403899ded012f727c1ba5ef7052ea9575a6046b5c27073bc`.
Run `generate_snow_texture.py` with NumPy and Pillow to regenerate the winter
albedo from the bundled photograph. Gazebo loads the baked JPEG directly.
