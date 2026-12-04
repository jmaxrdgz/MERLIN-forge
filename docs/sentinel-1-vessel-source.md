# Sentinel-1 vessel example

The figure uses a real Sentinel-1A VV single-look complex chip from the MIT-licensed [OpenSAR Insight Vessel Detection Dataset](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/e90a0c0465cfb8484b4f356ef968d976054f453a), produced by Indra Space, INTA, and Universidad de Alcalá with funding from ESA Φ-lab. Contains modified Copernicus Sentinel-1 data (2020).

- Source image: `DB_OPENSAR_VD_3719_SLC_VV.tiff` from `val/val_patches.tar.zst`.
- Source annotation: `DB_OPENSAR_VD_3719.xml` from `val/val_labels.tar.zst`. The VV chip is listed in the dataset's manually reviewed subset.
- Crop: zero-based rows `130:386` and columns `0:256` of the source image, with no interpolation or rescaling. The cyan box comes from the source annotation. It is not a model prediction.
- The [bundled NumPy array](../examples/sentinel-1-vessel.npy) stores the crop as a `(256, 256, 2)` little-endian signed 16-bit array in real, imaginary order. The source values are exactly representable in this format.

The dataset card specifies MIT. The copyright and permission notice below are from the [upstream project license](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/LICENSE).

## MIT License

Copyright (c) 2026 Indra Space

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
