# Anima Regional Attention

Forge Neo에서 Anima 모델로 **여러 캐릭터를 한 번에** 그릴 수 있게 해 주는 확장이에요.
그림의 왼쪽, 오른쪽처럼 위치마다 다른 프롬프트와 로라를 넣을 수 있어요.

![카나 × 니노](images/06_lora.webp)

- 캐릭터 로라를 영역마다 따로 걸 수 있어요. 로라 두 개를 써도 얼굴이 안 섞여요.
- 그림을 쪼개서 따로 그리는 게 아니라 한 장으로 같이 그려요. 그래서 안기, 볼 맞대기 같은 상호작용도 돼요.
- 사각형 대신 캔버스에 색칠해서 영역을 정할 수도 있어요.
- 누가 앞에 설지(Z), 자세를 먼저 잡을지(ramp)도 정할 수 있어요.
- 설정과 마스크가 이미지에 같이 저장돼요. PNG Info에서 불러오면 그대로 돌아와요.

## 이럴 때 쓰면 좋아요

사실 Anima는 문장만 잘 써도 단순한 2인 그림은 꽤 잘 나눠요.
이 확장은 그걸로 안 될 때 쓰면 돼요.

- **캐릭터 로라를 두 개 이상 쓸 때**: 로라는 문장으로 나눌 수가 없어서, 확장 없이 쓰면 그림 전체에 둘 다 걸려요.
- **누가 뭘 하는지 정해야 할 때**: 한 명이 다른 한 명을 안는다든가 하는 그림이요.
- **구도가 복잡할 때**: 기울어진 구도, 한 명이 누워 있는 구도, 키 차이가 나는 구도 같은 거요.

## 설치

Forge에서 **Extensions → Install from URL**에 아래 주소를 넣고 Install을 누른 다음, Forge를 재시작하면 돼요.

```
https://github.com/drawaing/anima-regional-attention
```

**Forge Neo + Anima 전용**이에요. SDXL 같은 다른 모델에서는 안 돼요.

## 기본 사용법

프롬프트에 `<rgn ...> ... </rgn>`로 영역을 나눠서 써요.

```
공통 프롬프트(구도, 배경, 인원수, 같이 하는 동작),
<rgn RW=0@0.5> <lora:왼쪽캐릭터:1> 왼쪽 캐릭터 설명 </rgn>
<rgn RW=0.5@1> <lora:오른쪽캐릭터:1> 오른쪽 캐릭터 설명 </rgn>
```

| 옵션 | 뜻 | 기본값 |
|---|---|---|
| `RW=a@b` | 가로 범위 (0 = 왼쪽 끝, 1 = 오른쪽 끝) | `0@1` |
| `RH=a@b` | 세로 범위 (0 = 맨 위, 1 = 맨 아래) | `0@1` |
| `S=값` | 영역 프롬프트 세기 | `1` |
| `Z=값` | 앞뒤 순서 (클수록 앞) | `0` |
| `M=A~F` | 캔버스에 칠한 마스크 색 | 없음 |

- `<rgn:...>`처럼 콜론을 쓰면 Forge가 로라 태그로 착각해요. `<rgn RW=...>`처럼 띄어쓰기로 써 주세요.
- 블록 안에 쓴 로라는 그 영역에만 들어가요. 블록 밖에 쓴 로라는 평소처럼 그림 전체에 들어가요. 화풍 로라는 밖에 쓰면 돼요.
- 영역 로라는 일반 로라보다 살짝 약하게 들어가요. 가중치를 0.1~0.2 정도 올려 주면 비슷해져요.

## 설정

txt2img 아래 **Anima Regional Attention** 메뉴에 있어요.

- **공통 비율** (기본 0.2): 영역 안에 공통 프롬프트가 얼마나 섞일지예요. 올리면 그림이 자연스럽게 이어지고, 내리면 캐릭터 구분이 뚜렷해져요.
- **경계 부드럽게** (기본 0.03): 영역 경계를 얼마나 부드럽게 섞을지예요. 너무 올리면 옆 캐릭터 특징이 섞여요.
- **공통 프롬프트를 각 영역 앞에 붙이기** (기본 켜짐): 화풍이나 배경 태그가 모든 영역에 똑같이 들어가게 해 줘요.
- **자세 먼저 잡기** (기본 0 = 꺼짐): 처음 몇 % 스텝 동안은 영역 효과를 약하게 시작해서, 전체 자세가 먼저 잡히게 해요.
  평소엔 0으로 두고, 키스나 포옹 자세가 안 나올 때만 10% 정도 줘 보세요. 20%를 넘기면 머리색 같은 특징이 흐려져요.
  Hires.fix 단계에는 적용되지 않아요.
- **영역 로라도 서서히 켜기** (기본 켜짐): 끄면 로라는 처음부터 다 들어가고, 프롬프트만 서서히 켜져요.

## 마스크로 영역 정하기

사각형으로 나누기 애매한 구도는 캔버스에 직접 칠하면 돼요.

1. **영역 마스크** 메뉴를 열고 **빈 캔버스 만들기**를 눌러요. 지금 설정된 가로/세로 크기로 캔버스가 생겨요.
2. **붓 A 빨강**으로 첫 번째 캐릭터 자리를, **붓 B 파랑**으로 두 번째 캐릭터 자리를 칠해요.
   C 초록, D 노랑, E 하늘, F 보라까지 6개를 쓸 수 있어요. 잘못 칠했으면 **지우개**나 Shift를 누른 채로 지우면 돼요.
3. 프롬프트에 `M=A`, `M=B`로 연결해요.

```
<rgn M=A> <lora:A:1> ...A 캐릭터... </rgn>
<rgn M=B> <lora:B:1> ...B 캐릭터... </rgn>
```

칠할 때 요령이에요.

- 얼굴, 머리, 몸통은 넉넉하게 칠해 주세요. 얼굴이 경계에 걸리면 옆 캐릭터 특징이 섞여요.
- 손이 닿는 곳이나 배경은 비워 두세요. 비워 둔 곳은 공통 프롬프트대로 자연스럽게 그려져요.
- 칠한 크기가 곧 캐릭터 크기예요. 키 차이를 내고 싶으면 작은 캐릭터를 낮게 칠하면 돼요.
- 프롬프트의 구도(dutch angle, lying 등)와 칠한 배치가 맞아야 잘 나와요.
- 영역을 너무 많이 나누면 하나하나가 약해져요. 캐릭터는 2~3명이 제일 안정적이에요.
- **마지막 결과를 밑그림으로** 버튼을 누르면 방금 뽑은 그림 위에 칠할 수 있어요.

## 앞뒤 순서 (Z)

두 영역이 겹치는 부분에서 누가 앞에 올지 정해요. 숫자가 클수록 앞이에요.

```
<rgn RW=0@0.65 Z=1> 앞사람 </rgn>
<rgn RW=0.35@1 Z=0> 뒷사람 </rgn>
```

무조건 그렇게 나오는 건 아니고 확률을 높여 주는 정도예요.
공통 프롬프트에 `one girl in front of the other` 같은 말을 같이 써 주면 더 잘 나와요.

## 프롬프트 쓸 때 팁

공통 프롬프트는 모든 영역 앞에 똑같이 붙어요.
그래서 `arms around waist` 같은 동작 태그를 공통에 넣으면 두 사람이 다 받아요. 누가 안는지가 매번 바뀌어요.

| 어디에 | 뭘 넣을지 |
|---|---|
| 공통 프롬프트 | 둘이 같이 하는 동작(`hug`, `kiss`, `cheek-to-cheek`), 배경, 구도, "누가 누구를 ~한다" 같은 문장 |
| 각 영역 | 캐릭터 태그, 그 사람만 하는 동작, 표정 |

- 영역 안에 `solo`는 넣지 마세요. 혼자 있는 그림으로 끌려가요. `1girl`은 괜찮아요.
- 상반신 구도에서 `RH`로 아래를 자르면 팔이나 허리가 영역 밖으로 나가서 자세가 망가져요.
- 손잡기처럼 손이 가운데로 모이는 그림은 가운데를 조금 비워 두면 좋아요. (`RW=0@0.45` / `RW=0.55@1`)

## 예시

모두 기본 설정이에요. (ER SDE / Beta, 30스텝, CFG 4)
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

`maid`처럼 센 태그는 옆으로 번지기 쉬워요. 번지면 `maid`를 빼고 옷 이름만 남겨 보세요.

### 3. 뒤에서 안기

![뒤에서 안기](images/03_hug.webp)

```
masterpiece, best quality, 2girls, hug, from side, upper body, sunset, outdoors,
the silver-haired girl hugs the orange-haired girl from behind
<rgn RW=0@0.55> 1girl, long silver hair, red eyes, black gothic dress, arms around waist, eyes closed </rgn>
<rgn RW=0.45@1> 1girl, short orange hair, green eyes, yellow hoodie, surprised, blush, open mouth </rgn>
```

안는 동작은 안는 사람 영역에만 넣었어요.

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

| 은발이 `Z=1` | 주황 머리가 `Z=1` |
|---|---|
| ![Z 1](images/05_z1.webp) | ![Z 2](images/05_z2.webp) |

```
masterpiece, best quality, 2girls, one girl in front of the other, looking at viewer, street, upper body
<rgn RW=0@0.65 Z=1> 1girl, long silver hair, red eyes, black gothic dress </rgn>
<rgn RW=0.35@1 Z=0> 1girl, short orange hair, green eyes, yellow hoodie </rgn>
```

오른쪽 그림은 `Z` 값만 서로 바꿨어요.

### 6. 캐릭터 로라 2개

![카나 × 니노](images/06_lora.webp)

```
masterpiece, best quality, 2girls, cheek-to-cheek, cheek press, heads together, looking at viewer, close-up, upper body, school hallway, indoors, sunlight,
the red-haired girl and the pink-haired girl press their cheeks together
<rgn RW=0@0.52> <lora:kana_arima_anima_xipa:1.1> @kana_arima, arima kana, 1girl, red hair, red eyes, short hair, bob cut, inverted bob, blunt bangs, no pupils, @kana_uniform, school uniform, blue jacket, ribbon, blush, nervous smile </rgn>
<rgn RW=0.48@1> <lora:Gotoubun-Nakano-Nino-Anima-3:1.1> Gotoubun-Nakano-Nino-Short, 1girl, magenta-pink bob haircut, blunt bangs, black butterfly hair ribbons, blue eyes, charcoal-grey blazer, white shirt, grin, peace sign </rgn>
```

머리색이 비슷한 두 캐릭터가 볼을 맞대고 있는데도 얼굴, 머리 장식, 옷이 안 섞여요.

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

같은 캐릭터 로라 두 개인데도, 어린 린 로라의 십자가 무늬 스웨터가 어린 린한테만 나와요.
파란 쪽을 낮게 칠해서 키 차이를 냈고, 쓰다듬는 손이 지나가는 가운데는 비워 뒀어요.

## 알아 두면 좋은 점

- Regional Prompter 같은 다른 영역 나누기 확장이랑 같이 켜면 안 돼요.
- 영역 안에서는 `[a:b:0.5]` 같은 프롬프트 바꾸기 문법이 안 먹어요.
- 배치 크기를 2 이상으로 할 때, 장마다 영역 구성이 다르면 로라는 첫 장 기준으로 들어가요.
- 마스크는 이미지에 작게 줄여서 저장돼요. 그래서 PNG Info로 불러오면 경계가 살짝 거칠어질 수 있어요.
- 잘 돌아가고 있으면 콘솔에 `[Regional Attn] N region(s) active`가 떠요.

## 삭제

`extensions/anima_regional_attention` 폴더를 지우고 Forge를 재시작하면 돼요.
