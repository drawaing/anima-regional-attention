# Anima Regional Attention v0.6

Forge Neo + Anima 전용 확장. 캔버스 하나에서 한 번에 그리면서, Anima의 cross-attention 안에서
**이미지 위치마다 다른 프롬프트를 참고**하게 만든다. (Regional Prompter Attention 모드와 같은 원리)

- 캔버스를 자르지 않으므로 두 캐릭터가 서로 보면서 그려진다 → 상호작용이 가능
- 전체 그림 위에 결과를 더하는 단계가 없으므로 "유령 캐릭터"가 구조적으로 생기지 않는다
- **영역별 로라**: 블록 안에 쓴 `<lora:...>`는 그 영역에만 적용된다
- **마스크 캔버스**: 직사각형 대신 색으로 칠한 모양으로 영역을 정한다 (6색)
- **앞뒤 순서(Z)**, **자세 먼저 잡기(ramp)**, PNG Info로 설정·마스크 되살리기

![카나 × 니노, 영역 로라](images/06_lora.webp)

## 언제 쓰나

Anima는 문장만으로도 단순한 2인 구도를 꽤 잘 나눈다. 이 확장은 그걸로 부족할 때 쓴다.

- **캐릭터 로라 여러 개**: 로라는 문장으로 나눌 수 없어서, 확장 없이는 그림 전체에 같이 걸린다
- **역할이 있는 상호작용**: 안기, 볼 맞대기처럼 누가 무엇을 하는지 정해야 할 때
- **마스크로 구도 잡기**: 기울어진 구도, 위아래 배치, 키 차이

## 설치

Forge → **Extensions** → **Install from URL**에 아래 주소를 넣고 Install → Forge 재시작.

```
https://github.com/drawaing/anima-regional-attention
```

**Forge Neo + Anima 전용**이다. SDXL 등 다른 모델에서는 동작하지 않는다.

## 문법

```
공통 프롬프트(구도, 배경, 인원수, 상호작용), <lora:전체에_쓸_스타일로라:0.5>,
<rgn RW=0@0.45> <lora:왼쪽캐릭터로라:0.8> 왼쪽 캐릭터 설명 </rgn>
<rgn RW=0.55@1> <lora:오른쪽캐릭터로라:0.9> 오른쪽 캐릭터 설명 </rgn>
```

| 키 | 의미 | 기본값 |
|---|---|---|
| `RW=a@b` | 가로 범위 (0~1) | `0@1` |
| `RH=a@b` | 세로 범위 (0~1) | `0@1` |
| `S=값` | 영역 프롬프트 강도 | `1` |
| `Z=값` | 앞뒤 순서, 클수록 앞 | `0` |
| `M=A~F` | 캔버스에 칠한 마스크 색 | 없음 |

- `<rgn` 뒤에는 **콜론(:) 없이 띄어쓰기**로 옵션을 적는다. (`<rgn:...>`로 쓰면 Forge가 로라 태그로 오인한다)
- 블록 안의 내용은 전체 프롬프트에서 빠지고, 해당 영역에서만 쓰인다.
- 블록 **밖**의 `<lora:...>`는 평소처럼 그림 전체에 적용된다 (스타일 로라용).
- 블록 **안**의 `<lora:이름:가중치>`는 그 영역에만 적용된다. 한 블록에 여러 개 써도 된다.

## 영역별 로라 동작 방식

- 이미지 토큰을 처리하는 레이어(self-attention, cross-attention q/out, MLP)는 영역 마스크 안에서만 로라 효과가 더해진다.
- cross-attention k/v(텍스트 쪽) 레이어는 그 영역의 프롬프트를 읽을 때만 로라가 적용된다.
- **AdaLN modulation 레이어(전체 레이어의 약 23%)는 적용하지 않는다.** 위치별로 값이 달라지지 않는 레이어라 영역 제한이 불가능하다. 그래서 같은 가중치라도 일반 로라보다 효과가 약간 약할 수 있다 → 가중치를 0.1~0.2 정도 올려서 보정.
- 콘솔에 `region 1: LoRA ... on 280 layers (AdaLN skipped)` 처럼 찍힌다.

## 마스크 영역 (M, v0.5)

직사각형 대신 캔버스에 색으로 칠한 모양으로 영역을 정한다 (Regional Prompter의 마스크 모드와 비슷).
Dutch angle, 누운 자세처럼 몸이 기울어진 구도용. 포즈 초안이나 시드 맞추기는 필요 없다.

1. 아코디언 안의 **영역 마스크**를 열고 **빈 캔버스 만들기**를 누른다 (위의 Width/Height 크기로 흰 캔버스가 생긴다).
2. **붓 A 빨강**를 누르고 첫 번째 캐릭터가 있을 자리를 칠한다. **붓 B 파랑**로 두 번째 캐릭터 자리를 칠한다.
   C(초록), D(노랑), E(하늘), F(보라)까지 6개 영역을 쓸 수 있다. 칠한 색은 반투명으로 보인다.
   **지우개** 버튼(또는 Shift 누른 채 칠하기)으로 지운다.
3. 프롬프트에서 `M=A`, `M=B`로 연결한다.

```
<rgn M=A> <lora:A:0.8> ...A 태그... </rgn>
<rgn M=B> <lora:B:0.9> ...B 태그... </rgn>
```

- 색은 비슷하기만 하면 된다 (빨강 = A, 파랑 = B, 초록 = C, 노랑 = D, 하늘 = E, 보라 = F). 흰색·회색·검정은 어느 영역도 아니다.
  파랑과 하늘색은 색상이 가까우니 색 선택기보다 붓 버튼을 쓰는 게 안전하다.
- 영역이 많을수록 영역 하나가 작아져 특징이 약해진다. 캐릭터는 2~3명이 가장 안정적이다.
- 빈 캔버스 대신 참고 그림을 올리고 그 위에 칠해도 된다. 붓 자국만 마스크로 쓰고, 올린 그림은 무시한다.
- 붓 자국 없이 색으로 칠한 마스크 이미지를 올리면 그 색으로 영역을 읽는다.
- 마스크 크기는 생성 해상도로 늘려 맞춘다. 비율이 다르면 콘솔에 경고가 찍힌다.
- `RW`/`RH`를 같이 쓰면 마스크와 직사각형이 겹친 부분만 영역이 된다. `Z`, 경계 부드럽게, 영역 로라 모두 마스크 모양을 따른다.
- **주의:** 마스크도 "그 위치에 그 프롬프트·로라를 적용"할 뿐이다. 모델이 얼굴을 마스크 밖에 그리면
  그 얼굴에는 로라가 덜 들어간다. 머리가 올 자리는 여유 있게 칠하고, 공통 프롬프트의 구도(dutch angle, upper body 등)와
  칠한 배치가 서로 맞게 한다.

## PNG Info로 설정 되살리기

생성 정보에 확장 설정(공통 비율, 경계 부드럽게, 공통 프롬프트 붙이기, 자세 먼저 잡기)과 칠한 마스크가 함께 저장된다.
PNG Info에서 **Send to txt2img**를 누르면 슬라이더와 마스크 캔버스가 그대로 돌아온다.
마스크는 작게 줄여 저장하므로(긴 변 128칸) 경계가 아주 조금 거칠어질 수 있다.

## 앞뒤 순서 (Z, v0.4)

영역이 겹치는 곳에서 누가 앞에 있는지 정한다. 기본값은 `Z=0`이고, 값이 클수록 앞이다.

```
<rgn RW=0@0.6 Z=1> <lora:앞사람:0.8> ... </rgn>
<rgn RW=0.4@1 RH=0@0.75> <lora:뒷사람:0.8> ... </rgn>
```

- 겹친 곳은 Z가 큰 영역이 먼저 가져가고, 남은 비율만 Z가 작은 영역에 간다 (영역 프롬프트와 로라 마스크 모두).
- Z가 같으면 지금처럼 반반 나눈다. 모든 영역의 Z가 같으면 v0.3과 결과가 똑같다.
- 앞뒤를 강제하는 기능은 아니고 확률을 높이는 정도다. 공통 프롬프트에
  `the girl on the left is in the foreground, the girl on the right stands behind her` 같은 문장을 같이 쓰면 좋다.
- 뒷사람 영역은 조금 작게, 아래쪽을 짧게(`RH=0@0.75` 등) 잡으면 원근감이 잘 난다.

## UI 설정 (txt2img 아래 "Anima Regional Attention" 아코디언)

- **공통 비율** (기본 0.2): 영역 안에서도 공통 프롬프트가 차지하는 비율. 높이면 전체 조화↑ 영역 분리↓
- **경계 부드럽게** (기본 0.03): 영역 경계를 부드럽게 섞는 폭 (로라 마스크에도 적용)
- **공통 프롬프트를 각 영역 앞에 붙이기**: 영역 프롬프트 앞에 공통 프롬프트를 붙일지 여부

- **자세 먼저 잡기** (ramp, 기본 0 = 꺼짐): 1차 생성 스텝의 앞 N% 동안 영역 효과를 0에서 1까지 서서히 올린다.
  초반에는 공통 프롬프트가 자세와 구도를 잡고, 그 뒤 영역 프롬프트와 로라가 캐릭터를 그린다.
  키스·포옹처럼 자세가 꼬이는 그림에서 10% 정도로 시험. 20% 이상이면 머리색·머리 모양 같은 큰 특징이 덜 반영된다.
  보통은 0으로 두고, 자세가 안 잡힐 때만 쓴다.
  Hires.fix 단계에는 적용되지 않는다 (Hires에서는 항상 100%).
- **영역 로라도 서서히 켜기** (기본 켜짐): 끄면 영역 로라는 첫 스텝부터 100%이고, 영역 프롬프트만 서서히 켜진다.

## 프롬프트 작성 규칙 (상호작용)

"공통 프롬프트를 각 영역 앞에 붙이기"가 켜져 있으면 공통 프롬프트가 **모든 영역 앞에 똑같이 붙는다.**
그래서 주어 없는 동작 태그(`arms around waist`, `hands on another's cheeks`)를 공통에 두면
양쪽 영역이 둘 다 받게 되고, 누가 어느 동작을 할지 시드마다 바뀐다.

| 어디에 | 무엇을 |
|---|---|
| 공통 프롬프트 | 둘이 같이 하는 것 (`2girls, kiss, hug, yuri`), 배경, 구도, 주어가 있는 역할 문장 |
| 각 영역 | 캐릭터 태그, 몸 방향 (`facing right, profile`), **그 사람만 하는 동작 태그** |

```
2girls, upper body, from side, (kiss:1.2), hug, yuri, pool,
the girl on the left holds the face of the girl on the right with both hands,
the girl on the right hugs the waist of the girl on the left,
<rgn RW=0@0.5> <lora:A:0.8> ...A 태그..., facing right, profile, hands on another's cheeks, holding another's face</rgn>
<rgn RW=0.55@1> <lora:B:0.9> ...B 태그..., facing left, profile, arms around another's waist</rgn>
```

- 가중치는 1.2 정도로. `(breast press:1.6)`처럼 강하면 몸이 붙어 팔이 엉킨다.
- upper body 구도에서 `RH`로 아래를 자르면 허리·팔 부분이 영역 밖이 되니 쓰지 않는다.

## 권장 사항

- 손잡기처럼 손이 가운데에 모이는 구도는 **가운데 구간을 비워 두기** (`RW=0@0.45` / `RW=0.55@1`).
  지금 방식은 캔버스를 자르지 않으므로 가운데를 비워도 유령 캐릭터가 생기지 않는다.
- 가로가 긴 해상도(1344×768 등) 권장.

## 제한

- 배치 크기 > 1에서 샘플마다 영역 구성이 다르면, 로라 마스크는 첫 샘플 기준으로 적용된다.
- 다른 영역 분할 확장(Regional Prompter 등)과 같이 켜지 말 것.
- 프롬프트 스케줄링 문법(`[a:b:0.5]`)은 영역 블록 안에서 지원하지 않는다.
- 콘솔에 `[Regional Attn] N region(s) active` 가 찍히면 동작 중이다.

## 예시

설정은 모두 기본값(공통 비율 0.2, 경계 0.03, ramp 0), ER SDE / Beta, 30스텝, CFG 4.
네거티브: `worst quality, low quality, bad anatomy, bad hands, extra fingers, blurry, watermark, text, nsfw, cleavage`

### 1. 기본 2인 분할

![기본 2인 분할](images/01_basic.webp)

```
masterpiece, best quality, 2girls, side by side, standing, looking at viewer, smile, cafe, indoors, upper body, medium breasts,
<rgn RW=0@0.5> On the left is a girl with long silver hair, red eyes and a black hair ribbon, wearing a black gothic dress with frills. </rgn>
<rgn RW=0.5@1> On the right is a girl with short orange hair, green eyes and a hairclip, wearing a yellow hoodie. </rgn>
```

### 2. 3인 분할

![3인 분할](images/02_three.webp)

```
masterpiece, best quality, 3girls, standing in a row, looking at viewer, white background, simple background, upper body
<rgn RW=0@0.33> 1girl, long black hair, blue eyes, glasses, school uniform, serafuku </rgn>
<rgn RW=0.34@0.66> 1girl, pink twintails, purple eyes, maid, maid headdress, black maid dress, white apron </rgn>
<rgn RW=0.67@1> 1girl, blonde hair, short hair, yellow eyes, white lab coat, black turtleneck </rgn>
```

- 영역끼리 겹치지 않게 나눈다. `maid`처럼 강한 개념은 옆 영역으로 번지기 쉬우니, 번지면 옷 이름만 남긴다.

### 3. 상호작용 (역할 분리)

![뒤에서 안기](images/03_hug.webp)

```
masterpiece, best quality, 2girls, hug, from side, upper body, sunset, outdoors,
the silver-haired girl hugs the orange-haired girl from behind
<rgn RW=0@0.55> 1girl, long silver hair, red eyes, black gothic dress, arms around waist, eyes closed </rgn>
<rgn RW=0.45@1> 1girl, short orange hair, green eyes, yellow hoodie, surprised, blush, open mouth </rgn>
```

- 안는 동작(`arms around waist`)은 안는 사람 영역에만 쓴다. 공통에 두면 역할이 시드마다 바뀐다.

### 4. 마스크 (위아래 배치)

| 마스크 | 결과 |
|---|---|
| ![마스크](images/04_mask_canvas.png) | ![침대 위](images/04_mask.webp) |

```
masterpiece, best quality, 2girls, dutch angle, lying on bed, from above, bedroom,
the silver-haired girl is on top of the orange-haired girl
<rgn M=A> 1girl, long silver hair, red eyes, black gothic dress, smile </rgn>
<rgn M=B> 1girl, short orange hair, green eyes, yellow hoodie, lying, on back, blush </rgn>
```

### 5. 앞뒤 순서 (Z)

| 은발 `Z=1` | 주황 머리 `Z=1` |
|---|---|
| ![Z 1](images/05_z1.webp) | ![Z 2](images/05_z2.webp) |

```
masterpiece, best quality, 2girls, one girl in front of the other, looking at viewer, street, upper body
<rgn RW=0@0.65 Z=1> 1girl, long silver hair, red eyes, black gothic dress </rgn>
<rgn RW=0.35@1 Z=0> 1girl, short orange hair, green eyes, yellow hoodie </rgn>
```

- 오른쪽 그림은 두 영역의 `Z` 값만 서로 바꿨다.

### 6. 영역 로라 (캐릭터 로라 2개)

![카나 × 니노](images/06_lora.webp)

```
masterpiece, best quality, 2girls, cheek-to-cheek, cheek press, heads together, looking at viewer, close-up, upper body, school hallway, indoors, sunlight,
the red-haired girl and the pink-haired girl press their cheeks together
<rgn RW=0@0.52> <lora:kana_arima_anima_xipa:1.1> @kana_arima, arima kana, 1girl, red hair, red eyes, short hair, bob cut, inverted bob, blunt bangs, no pupils, @kana_uniform, school uniform, blue jacket, ribbon, blush, nervous smile </rgn>
<rgn RW=0.48@1> <lora:Gotoubun-Nakano-Nino-Anima-3:1.1> Gotoubun-Nakano-Nino-Short, 1girl, magenta-pink bob haircut, blunt bangs, black butterfly hair ribbons, blue eyes, charcoal-grey blazer, white shirt, grin, peace sign </rgn>
```

- 머리색이 비슷한 두 캐릭터가 볼을 맞대도 얼굴·머리 장식·옷이 섞이지 않는다.
- 영역 안에는 `solo`를 쓰지 않는다. 혼자 있는 구도로 끌려간다.

### 7. 마스크 + 영역 로라 (키 차이)

| 마스크 | 결과 |
|---|---|
| ![마스크](images/07_mask_lora_canvas.png) | ![린 × 어린 린](images/07_mask_lora.webp) |

```
masterpiece, best quality, 2girls, height difference, headpat, standing, looking at another, smile, school courtyard, outdoors, cowboy shot, sunlight,
the tall girl on the left gently pats the head of the small girl on the right
<rgn M=A> <lora:Rin-vn-anima:1.1> rinvn, 1girl, black hair, aqua eyes, long hair, two side up, ribbon, red shirt, black skirt, pleated skirt, black thighhighs, zettai ryouiki, homurahara academy school uniform, gentle smile, arm up, hand on another's head </rgn>
<rgn M=B> <lora:Rin_Tohsaka_anima_v100:1.1> JSRin, tohsaka rin, 1girl, child, aged down, two side up, cross print red sweater, black pleated skirt, black thighhighs, looking up, blush, happy </rgn>
```

- 같은 캐릭터의 두 로라인데도, 십자가 무늬 스웨터(어린 린 로라)가 어린 린에게만 나온다.
- 파란 영역을 낮게 칠하면 키 차이가 그대로 나온다. 쓰다듬는 손이 지나가는 가운데는 비워 둔다.

## 제거

이 폴더(`extensions/anima_regional_attention`)를 지우고 Forge를 재시작하면 된다.
