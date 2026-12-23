# Auto mask models

The **auto mask** button uses these models. They are not part of this
repository: the extension downloads them into this folder the first time the
button is pressed (about 175 MB, each file checked against a pinned sha256),
straight from the sources below. They are not covered by this extension's own
MIT license (`../LICENSE`); each keeps its original license. The files are
saved unmodified; only the file names differ from the sources.

## anime_head_detect_v2.0_s_yv11.pt

- Source: [deepghs/anime_head_detection](https://huggingface.co/deepghs/anime_head_detection),
  file `head_detect_v2.0_s_yv11/model.pt`
- Author: DeepGHS
- License: MIT

```text
MIT License

Copyright (c) DeepGHS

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

## anime_person_detect_v1.1_s.pt

- Source: [deepghs/anime_person_detection](https://huggingface.co/deepghs/anime_person_detection),
  file `person_detect_v1.1_s/model.pt`
- Author: DeepGHS
- License: MIT (same text and notice as above)

## anime_yolov8m_seg_akitop_v3.pt

- Source: [AkitoP/Anime-yolov8-seg](https://huggingface.co/AkitoP/Anime-yolov8-seg),
  file `ver3 - 简单+增强+coco2017.pt`
- Author: AkitoP
- License: [Creative Commons Attribution-ShareAlike 3.0 (CC BY-SA 3.0)](https://creativecommons.org/licenses/by-sa/3.0/)
- This file is distributed under CC BY-SA 3.0. Any modified version of it must
  be shared under the same license.

## sam2.1_t.pt

- Source: [ultralytics/assets release v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0),
  file `sam2.1_t.pt` (Ultralytics packaging of Meta's SAM 2.1 tiny checkpoint,
  [facebookresearch/sam2](https://github.com/facebookresearch/sam2))
- Author: Meta Platforms, Inc.
- License: Apache License 2.0, <https://www.apache.org/licenses/LICENSE-2.0>
- The file name must stay `sam2.1_t.pt`: ultralytics picks the model layout from it.
