# Third-party code and data

[LithoBench](https://github.com/shelljane/lithobench) provides the simulator, evaluation routines, layout parser, dataset loader, ICCAD-13 benchmark inputs and optical kernels used here. Its checkout also contains the adaptive-boxes dependency used by the evaluation module. These resources are obtained separately. See the upstream repository for citation information and dataset access.

The site compilation in `ilt/optics.py` follows the sampling rules in `pyilt/evaluation.py`. The following notice applies to LithoBench code and adaptations of it. It does not assign a license to the authors' original code, weights or the benchmark data.

```text
MIT License

Copyright (c) 2023 Su Zheng

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
