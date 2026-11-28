# Third-party notices

The model weights used by this project are downloaded at install time from the
Hugging Face Hub at pinned revisions; they are not bundled in this repository.
This file records the licenses and attributions that apply to those weights and
to the dependencies in `requirements.txt`.

## 1. microsoft/deberta-v3-large (MIT)

Upstream license text, verbatim from github.com/microsoft/DeBERTa LICENSE:

```
MIT License

Copyright (c) Microsoft Corporation.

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

## 2. desklib/ai-text-detector-v1.01 (card declares MIT)

Revision pinned: `5fdea974cd4287c61674951ec78803aa274e2fb7`
Source: https://huggingface.co/desklib/ai-text-detector-v1.01

The upstream model card declares `license: mit` but ships no LICENSE file and
no copyright line. This notice reproduces the standard MIT grant with the
licensor attribution from the card:

```
MIT License — desklib/ai-text-detector-v1.01

Copyright (c) Desklib.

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

## 3. ShantanuT01/vanguard-ai-text-detector (card declares MIT for the author's delta)

Revision pinned: `823061be63b90f2b42f64ac1e1f82772e872533b`
Source: https://huggingface.co/ShantanuT01/vanguard-ai-text-detector

The card declares `license: [mit]` for the fine-tuning delta only. The base
weights, answerdotai/ModernBERT-large, remain Apache License 2.0 — see the
Apache section below and NOTICE.

```
MIT License — ShantanuT01/vanguard-ai-text-detector (author's contributions)

Copyright (c) Shantanu Thorat.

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

## 4. answerdotai/ModernBERT-large (Apache License 2.0)

Source: https://huggingface.co/answerdotai/ModernBERT-large
The upstream README states the model architectures, model weights, and
training codebase are under the Apache License 2.0. Attribution:
"ModernBERT is a collaboration between Answer.AI, LightOn, and friends."
The upstream distribution includes no NOTICE file. The full Apache License 2.0
text is included in this repository (see LICENSE).

## 5. Python dependencies (from requirements.txt)

| Package | Version | License |
|---|---|---|
| torch | 2.11.0 | BSD-3-Clause |
| transformers | 5.20.2 | Apache-2.0 |
| tokenizers | 0.23.3 | Apache-2.0 |
| safetensors | 0.8.0 | Apache-2.0 |
| numpy | 2.3.5 | BSD-3-Clause |
| huggingface-hub | 2.3.0 | Apache-2.0 |

Note: `scripts/evaluate.py`-family tooling additionally uses pandas and
scikit-learn when generating evaluation tables; both are BSD-3-Clause.
