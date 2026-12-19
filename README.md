# Anima Regional Attention

Forge Neo에서 Anima 모델로 여러 캐릭터를 한 장에 생성하기 위한 확장으로, 이미지 위치마다 다른 프롬프트와 로라를 적용한다.

![카나 × 니노](images/06_lora.webp)

- 캐릭터 로라 영역별 분리 적용 (로라 여러 개 사용 시에도 얼굴 섞임 없음)
- 이미지를 자르지 않고 한 장으로 생성하여 안기, 볼 맞대기 등 상호작용 가능
- 사각형 범위 또는 캔버스 마스크로 영역 지정
- 앞뒤 순서(Z), 자세 우선 생성(ramp) 지원
- 설정과 마스크를 생성 정보에 저장, PNG Info에서 복원

## 용도

Anima는 문장만 잘 써도 단순한 2인 그림은 꽤 잘 나누기 때문에, 이 확장은 3인 이상 구도, 캐릭터 로라 분리, 역할이 정해진 상호작용, 기울어지거나 키 차이가 나는 복잡한 구도에 초점을 둔다.
특히 로라는 문장으로 나눌 수 없어 확장 없이 사용하면 그림 전체에 함께 적용되므로, 캐릭터 로라를 두 개 이상 쓸 때 효과가 가장 크다.

## 설치

Forge의 **Extensions → Install from URL**에 아래 주소를 넣어 설치한 뒤 Forge를 재시작한다.

```
https://github.com/drawaing/anima-regional-attention
```

Forge Neo + Anima 전용이며 SDXL 등 다른 모델에서는 동작하지 않는다.

## 기본 사용법

프롬프트 안에서 `<rgn ...> ... </rgn>`으로 영역을 나눈다.

```
공통 프롬프트(구도, 배경, 인원수, 같이 하는 동작),
<rgn RW=0@0.5> <lora:왼쪽캐릭터:1> 왼쪽 캐릭터 설명 </rgn>
<rgn RW=0.5@1> <lora:오른쪽캐릭터:1> 오른쪽 캐릭터 설명 </rgn>
```

| 옵션 | 뜻 | 기본값 |
|---|---|---|
| `RW=a@b` | 가로 범위 (0이 왼쪽 끝, 1이 오른쪽 끝) | `0@1` |
| `RH=a@b` | 세로 범위 (0이 맨 위, 1이 맨 아래) | `0@1` |
| `S=값` | 영역 프롬프트 세기 | `1` |
| `Z=값` | 앞뒤 순서 (클수록 앞) | `0` |
| `M=A~F` | 캔버스에 칠한 마스크 색 | 없음 |

- `<rgn:...>`처럼 콜론을 붙이면 Forge가 로라 태그로 인식하므로 `<rgn RW=...>`처럼 띄어 쓰기
- 블록 안 로라는 해당 영역에만, 블록 밖 로라는 그림 전체에 적용 (화풍 로라는 블록 밖에 배치)
- 영역 로라는 일부 레이어에 적용되지 않아 일반 로라보다 약간 약함 → 가중치 0.1~0.2 상향 권장

## 설정

txt2img 아래 **Anima Regional Attention** 메뉴에서 조절한다.

- **공통 비율** (기본 0.2): 영역 안에 공통 프롬프트가 섞이는 비율. 높을수록 자연스러운 연결, 낮을수록 뚜렷한 캐릭터 구분
- **경계 부드럽게** (기본 0.03): 영역 경계를 섞는 폭. 너무 크면 옆 캐릭터 특징이 섞임
- **공통 프롬프트를 각 영역 앞에 붙이기** (기본 켜짐): 화풍과 배경 태그를 모든 영역에 동일하게 적용
- **자세 먼저 잡기** (기본 0, 꺼짐): 1차 생성 초반 N% 스텝 동안 영역 효과를 서서히 올려 전체 자세를 먼저 잡는 기능. 키스, 포옹 자세가 안 나올 때만 10% 안팎으로 사용 (20% 초과 시 머리색 등 특징 약화). Hires.fix 단계에는 미적용
- **영역 로라도 서서히 켜기** (기본 켜짐): 끄면 로라는 첫 스텝부터 전부 적용되고 프롬프트만 서서히 켜짐

## 마스크 영역

사각형으로 나누기 어려운 구도는 캔버스에 직접 칠해 영역을 지정한다.

1. **영역 마스크** 메뉴에서 **빈 캔버스 만들기**를 누르면 현재 가로·세로 크기의 캔버스가 생성된다.
2. **붓 A 빨강**, **붓 B 파랑** 순으로 각 캐릭터 자리를 칠한다. C 초록, D 노랑, E 하늘, F 보라까지 최대 6개 영역을 쓸 수 있고, **지우개**나 Shift를 누른 채 칠해서 지운다.
3. 프롬프트에서 `M=A`, `M=B`로 연결한다.

```
<rgn M=A> <lora:A:1> ...A 캐릭터... </rgn>
<rgn M=B> <lora:B:1> ...B 캐릭터... </rgn>
```

- 얼굴, 머리, 몸통은 넉넉하게 칠하기 (얼굴이 경계에 걸리면 옆 캐릭터 특징이 섞임)
- 손이 닿는 곳과 배경은 비워 두기 (공통 프롬프트대로 자연스럽게 그려짐)
- 칠한 크기가 캐릭터 크기에 반영되므로, 작은 캐릭터를 낮게 칠해 키 차이 표현 가능
- 프롬프트의 구도(dutch angle, lying 등)와 칠한 배치를 일치시키기
- 영역이 많을수록 각 영역 효과가 약해짐 (캐릭터 2~3명이 가장 안정적)
- **마지막 결과를 밑그림으로** 버튼으로 직전 결과 위에 칠하기 가능

## 앞뒤 순서 (Z)

영역이 겹치는 부분에서 Z 값이 큰 쪽을 앞에 배치한다.

```
<rgn RW=0@0.65 Z=1> 앞사람 </rgn>
<rgn RW=0.35@1 Z=0> 뒷사람 </rgn>
```

순서를 강제하는 기능이 아니라 확률을 높이는 기능이므로, 공통 프롬프트에 `one girl in front of the other` 같은 문장을 함께 넣는 것이 좋다.

## 프롬프트 작성 요령

공통 프롬프트는 모든 영역 앞에 동일하게 붙기 때문에, `arms around waist` 같은 동작 태그를 공통에 넣으면 두 사람 모두 그 동작을 받아 역할이 시드마다 바뀐다.
따라서 둘이 함께 하는 동작만 공통에 두고, 한 사람만 하는 동작은 그 사람의 영역에 넣어야 한다.

| 위치 | 넣을 내용 |
|---|---|
| 공통 프롬프트 | 함께 하는 동작(`hug`, `kiss`, `cheek-to-cheek`), 배경, 구도, "누가 누구를 ~한다" 형태의 문장 |
| 각 영역 | 캐릭터 태그, 그 사람만 하는 동작, 표정 |

- 영역 안 `solo` 사용 금지 (단독 구도로 끌려감). `1girl`은 문제없음
- 상반신 구도에서 `RH`로 아래를 자르지 않기 (팔과 허리가 영역 밖으로 빠져 자세 붕괴)
- 손잡기처럼 손이 가운데로 모이는 구도는 가운데를 약간 비우기 (`RW=0@0.45` / `RW=0.55@1`)

## 예시

모두 기본 설정(ER SDE / Beta, 30스텝, CFG 4)으로 생성했다.
네거티브: `worst quality, low quality, bad anatomy, bad hands, extra fingers, blurry, watermark, text, nsfw, cleavage`

### 1. 기본 2인

![기본 2인](images/01_basic.webp)

```
masterpiece, best quality, 2girls, side by side, standing, looking at viewer, smile, cafe, indoors, upper body, medium breasts,
<rgn RW=0@0.5> On the left is a girl with long silver hair, red eyes and a black hair ribbon, wearing a black gothic dress with frills. </rgn>
<rgn RW=0.5@1> On the right is a girl with short orange hair, green eyes and a hairclip, wearing a yellow hoodie. </rgn>
```

### 2. 3인

![3인](images/02_three.webp)

```
masterpiece, best quality, 3girls, standing in a row, looking at viewer, white background, simple background, upper body
<rgn RW=0@0.33> 1girl, long black hair, blue eyes, glasses, school uniform, serafuku </rgn>
<rgn RW=0.34@0.66> 1girl, pink twintails, purple eyes, maid, maid headdress, black maid dress, white apron </rgn>
<rgn RW=0.67@1> 1girl, blonde hair, short hair, yellow eyes, white lab coat, black turtleneck </rgn>
```

`maid`처럼 강한 태그는 옆 영역으로 번지기 쉬우므로, 번질 경우 `maid`를 빼고 옷 이름만 남긴다.

### 3. 뒤에서 안기

![뒤에서 안기](images/03_hug.webp)

```
masterpiece, best quality, 2girls, hug, from side, upper body, sunset, outdoors,
the silver-haired girl hugs the orange-haired girl from behind
<rgn RW=0@0.55> 1girl, long silver hair, red eyes, black gothic dress, arms around waist, eyes closed </rgn>
<rgn RW=0.45@1> 1girl, short orange hair, green eyes, yellow hoodie, surprised, blush, open mouth </rgn>
```

안는 동작은 안는 사람의 영역에만 넣어 역할을 고정했다.

### 4. 마스크로 위아래 배치

| 마스크 | 결과 |
|---|---|
| ![마스크](images/04_mask_canvas.png) | ![침대 위](images/04_mask.webp) |

```
masterpiece, best quality, 2girls, dutch angle, lying on bed, from above, bedroom,
the silver-haired girl is on top of the orange-haired girl
<rgn M=A> 1girl, long silver hair, red eyes, black gothic dress, smile </rgn>
<rgn M=B> 1girl, short orange hair, green eyes, yellow hoodie, lying, on back, blush </rgn>
```

### 5. 앞뒤 순서

| 은발 `Z=1` | 주황 머리 `Z=1` |
|---|---|
| ![Z 1](images/05_z1.webp) | ![Z 2](images/05_z2.webp) |

```
masterpiece, best quality, 2girls, one girl in front of the other, looking at viewer, street, upper body
<rgn RW=0@0.65 Z=1> 1girl, long silver hair, red eyes, black gothic dress </rgn>
<rgn RW=0.35@1 Z=0> 1girl, short orange hair, green eyes, yellow hoodie </rgn>
```

오른쪽은 `Z` 값만 서로 바꿔 생성했다.

### 6. 캐릭터 로라 2개

![카나 × 니노](images/06_lora.webp)

```
masterpiece, best quality, 2girls, cheek-to-cheek, cheek press, heads together, looking at viewer, close-up, upper body, school hallway, indoors, sunlight,
the red-haired girl and the pink-haired girl press their cheeks together
<rgn RW=0@0.52> <lora:kana_arima_anima_xipa:1.1> @kana_arima, arima kana, 1girl, red hair, red eyes, short hair, bob cut, inverted bob, blunt bangs, no pupils, @kana_uniform, school uniform, blue jacket, ribbon, blush, nervous smile </rgn>
<rgn RW=0.48@1> <lora:Gotoubun-Nakano-Nino-Anima-3:1.1> Gotoubun-Nakano-Nino-Short, 1girl, magenta-pink bob haircut, blunt bangs, black butterfly hair ribbons, blue eyes, charcoal-grey blazer, white shirt, grin, peace sign </rgn>
```

머리색이 비슷한 두 캐릭터가 볼을 맞댄 상태에서도 얼굴, 머리 장식, 옷이 섞이지 않는다.

### 7. 마스크 + 캐릭터 로라 (키 차이)

| 마스크 | 결과 |
|---|---|
| ![마스크](images/07_mask_lora_canvas.png) | ![린 × 어린 린](images/07_mask_lora.webp) |

```
masterpiece, best quality, 2girls, height difference, headpat, standing, looking at another, smile, school courtyard, outdoors, cowboy shot, sunlight,
the tall girl on the left gently pats the head of the small girl on the right
<rgn M=A> <lora:Rin-vn-anima:1.1> rinvn, 1girl, black hair, aqua eyes, long hair, two side up, ribbon, red shirt, black skirt, pleated skirt, black thighhighs, zettai ryouiki, homurahara academy school uniform, gentle smile, arm up, hand on another's head </rgn>
<rgn M=B> <lora:Rin_Tohsaka_anima_v100:1.1> JSRin, tohsaka rin, 1girl, child, aged down, two side up, cross print red sweater, black pleated skirt, black thighhighs, looking up, blush, happy </rgn>
```

같은 캐릭터의 로라 두 개를 사용했음에도 어린 린 로라의 십자가 무늬 스웨터는 어린 린에게만 나타난다.
파란 영역을 낮게 칠해 키 차이를 만들었고, 쓰다듬는 손이 지나가는 가운데는 비워 두었다.

## 주의 사항

- Regional Prompter 등 다른 영역 분할 확장과 동시 사용 불가
- 영역 블록 안에서 `[a:b:0.5]` 같은 프롬프트 전환 문법 미지원
- 배치 크기 2 이상에서 장마다 영역 구성이 다르면 로라는 첫 장 기준으로 적용
- 마스크는 축소 저장되므로 PNG Info 복원 시 경계가 약간 거칠어질 수 있음
- 정상 동작 시 콘솔에 `[Regional Attn] N region(s) active` 출력

## 삭제

`extensions/anima_regional_attention` 폴더를 지우고 Forge를 재시작한다.
