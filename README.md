# Anima Regional Attention

**Anima Regional Attention**은 Forge Neo에서 Anima 모델을 사용할 때, 하나의 이미지 안에 여러 캐릭터를 보다 정교하게 배치하고 표현할 수 있도록 도와주는 확장 프로그램입니다.

일반적인 프롬프트만으로도 여러 캐릭터를 함께 생성할 수 있지만, 캐릭터마다 서로 다른 LoRA를 적용하거나 각자의 외형과 동작을 명확하게 구분해야 하는 경우에는 한계가 있습니다.

이 확장 프로그램은 이미지의 특정 영역에 개별 프롬프트와 LoRA를 적용하는 방식으로 이러한 문제를 보완합니다. 이를 통해 캐릭터별 특징을 유지하면서도 하나의 이미지 안에서 자연스러운 상호작용을 구현할 수 있습니다.

주요 기능은 다음과 같습니다.

- **영역별 LoRA 적용:** 캐릭터마다 서로 다른 LoRA를 적용할 수 있습니다. 여러 LoRA를 동시에 사용하더라도 캐릭터의 외형이나 의상이 서로 섞이는 현상을 줄일 수 있습니다.
- **자연스러운 캐릭터 상호작용:** 캐릭터를 각각 따로 생성하는 것이 아니라 하나의 이미지에서 함께 생성하므로 포옹이나 볼을 맞대는 장면처럼 캐릭터 간 상호작용을 표현할 수 있습니다.
- **박스와 마스크로 영역 지정:** 박스를 끌어서 배치하거나, 캔버스에 직접 색을 칠해 캐릭터가 위치할 영역을 지정할 수 있습니다.
- **자동 박스와 자동 마스크:** 버튼을 누르면 그림에서 인물을 찾아 박스나 마스크를 대신 만들어 줍니다. 필요한 부분만 고쳐서 쓰면 됩니다.
- **앞뒤 순서 제어:** 박스를 쌓는 순서로, 겹친 곳을 어느 캐릭터가 차지할지 정할 수 있습니다.
- **설정 정보 저장:** 영역 설정과 마스크가 이미지에 함께 저장되므로 PNG Info를 통해 기존 생성 환경을 다시 불러올 수 있습니다.

![카나 × 니노](images/06_lora.webp)

## 이런 경우에 사용하면 좋습니다

Anima는 프롬프트만으로도 간단한 2인 구도를 비교적 자연스럽게 생성할 수 있습니다. 따라서 모든 다인 구도에 이 확장 프로그램이 필요한 것은 아닙니다.

다만 캐릭터별 특징을 명확하게 구분하거나 복잡한 구도를 구현해야 한다면 Regional Attention을 활용하는 것이 좋습니다.

대표적인 사용 사례는 다음과 같습니다.

- **서로 다른 캐릭터 LoRA를 사용하는 경우:** LoRA는 기본적으로 이미지 전체에 영향을 주기 때문에 두 개 이상의 캐릭터 LoRA를 함께 사용하면 외형이나 의상이 서로 섞일 수 있습니다. 영역별로 LoRA를 분리하면 이러한 현상을 줄일 수 있습니다.
- **캐릭터별 동작을 구분해야 하는 경우:** 한 캐릭터가 다른 캐릭터를 안거나 머리를 쓰다듬는 장면처럼 누가 어떤 동작을 수행하는지 명확하게 지정할 수 있습니다.
- **복잡한 구도를 구현해야 하는 경우:** 기울어진 화면, 누워 있는 자세, 캐릭터 간 키 차이 등 일반적인 좌우 분할만으로 표현하기 어려운 구도에 활용할 수 있습니다.

## 설치

Forge의 **Extensions → Install from URL** 메뉴에서 아래 저장소 주소를 입력한 다음 Install을 선택합니다.

```text
https://github.com/drawaing/anima-regional-attention
```

설치가 완료되면 Forge를 재시작해야 확장 프로그램이 정상적으로 적용됩니다.

이 확장 프로그램은 **Forge Neo와 Anima 모델을 대상으로 제작**되었으며, SDXL 등 다른 모델에서는 정상적으로 동작하지 않습니다.

## 기본 사용법

Regional Attention은 프롬프트 내부에서 `<rgn ...> ... </rgn>` 태그를 사용해 영역을 구분합니다.

각 영역에는 해당 위치에 적용할 캐릭터 설명과 LoRA를 작성할 수 있으며, 영역 바깥에 작성한 프롬프트는 전체 이미지에 공통으로 적용됩니다.

기본적인 작성 형태는 다음과 같습니다.

```text
공통 프롬프트(구도, 배경, 인원수, 함께 수행하는 동작),

<rgn M=A> <lora:왼쪽캐릭터:1> 왼쪽 캐릭터 설명 </rgn>
<rgn M=B> <lora:오른쪽캐릭터:1> 오른쪽 캐릭터 설명 </rgn>
```

`M=A`, `M=B`의 위치는 **Anima Regional Attention** 메뉴의 **박스** 탭이나 **마스크** 탭에서 정합니다. **대부분의 구도에는 마스크를 권합니다.** 사람 모양대로 칠할 수 있어, 캐릭터가 겹치거나 서로 닿아도 특징이 덜 섞입니다. 나란히 서 있는 정도의 간단한 구도라면 박스 탭에서 **2명**을 누르는 것이 가장 빠릅니다. 이미지를 절반씩 나누어 왼쪽에 A, 오른쪽에 B를 배치합니다. 위아래로 나누려면 **↔ 가로** 버튼을 눌러 **↕ 세로**로 바꾸면 됩니다.

화면에서 배치하는 대신 `<rgn RW=0@0.5>`, `<rgn RW=0.5@1>`처럼 숫자로 직접 적을 수도 있습니다.

영역을 지정할 때 사용할 수 있는 주요 옵션은 다음과 같습니다.

| 옵션 | 설명 | 기본값 |
|---|---|---|
| `RW=a@b` | 이미지의 가로 영역을 지정합니다. 0은 왼쪽 끝, 1은 오른쪽 끝을 의미합니다. | `0@1` |
| `RH=a@b` | 이미지의 세로 영역을 지정합니다. 0은 위쪽 끝, 1은 아래쪽 끝을 의미합니다. | `0@1` |
| `Z=값` | 영역이 겹친 곳을 누가 차지할지 정합니다. 값이 큰 쪽이 가져갑니다. 박스는 쌓은 순서로 자동 지정되므로 보통 적지 않아도 되고, 직접 적으면 적은 값이 우선합니다. | `0` |
| `M=A~F` | 켜진 탭의 박스 또는 마스크 색상을 해당 영역과 연결합니다. | 없음 |

사용 시 주의할 사항도 있습니다.

- **태그 작성 형식:** `<rgn:...>`처럼 태그 뒤에 콜론을 붙이면 Forge가 LoRA 태그로 잘못 인식할 수 있습니다. 반드시 `<rgn RW=...>`처럼 태그 이름과 옵션 사이를 공백으로 구분해야 합니다.
- **LoRA 적용 범위:** 영역 내부에 작성한 LoRA는 해당 영역에만 적용됩니다. 반대로 영역 바깥에 작성한 LoRA는 기존 방식과 동일하게 이미지 전체에 적용되므로, 화풍 LoRA는 공통 프롬프트 영역에 배치하면 됩니다.
- **영역 LoRA 가중치:** 영역 내부에 적용한 LoRA는 일반적인 전체 적용 방식보다 영향력이 다소 약하게 나타날 수 있습니다. 기존 결과와 비슷한 강도를 원한다면 LoRA 가중치를 약 0.1~0.2 정도 높여 조정해 볼 수 있습니다.

## 설정

확장 프로그램의 세부 설정은 txt2img 화면 아래에 있는 **Anima Regional Attention** 메뉴에서 확인할 수 있습니다.

각 설정은 영역 간 특징이 얼마나 섞일지에 영향을 줍니다.

### 공통 비율 (기본값: 0.15)

각 영역에 공통 프롬프트가 얼마나 반영될지 결정하는 설정입니다.

값을 높이면 배경이나 전체적인 분위기가 각 영역에 더 많이 반영되어 캐릭터 간 연결이 자연스러워질 수 있습니다. 반대로 값을 낮추면 각 영역의 독립성이 높아져 캐릭터별 외형을 구분하기 쉬워집니다.

캐릭터의 특징이 서로 섞이는 경우에는 값을 낮춰 보고, 영역 사이의 연결이 부자연스러운 경우에는 조금씩 높여 조정하는 것이 좋습니다.

### 경계 부드럽게 (기본값: 0.02)

서로 다른 영역이 만나는 경계를 얼마나 부드럽게 연결할지 결정합니다.

값을 높이면 영역 사이의 전환이 부드러워지지만, 지나치게 높이면 인접한 캐릭터의 외형이나 특징이 서로 섞일 수 있습니다.

캐릭터 간 구분이 중요한 경우에는 기본값에 가깝게 유지하는 것을 권장합니다.

### 공통 프롬프트를 각 영역 앞에 붙이기 (기본값: 활성화)

공통 프롬프트를 각 영역의 프롬프트 앞부분에 함께 적용하는 옵션입니다.

이 설정을 활성화하면 화풍, 배경, 전체적인 구도와 같은 공통 요소가 모든 영역에 동일하게 반영됩니다.

특별한 이유가 없다면 기본 설정을 유지하는 것이 좋습니다.

### 영역이 사람 따라가기 (실험, 기본값: 꺼짐)

그리는 중에 얼굴을 찾아 영역을 그 자리로 옮깁니다. 4~5명처럼 사람이 정해 둔 영역에서 벗어나기 쉬운 장면에 켜 보세요.

- 얼굴이 가려져 사람 수만큼 찾지 못하면 영역을 옮기지 않습니다.
- 배치 크기 1에서만 동작합니다. 여러 장은 배치 횟수로 뽑으세요.

## 박스로 영역 지정하기

메뉴의 **박스** 탭과 **마스크** 탭 중 **켜져 있는 탭의 위치로 생성**합니다. 탭을 바꿔도 다른 탭에서 만든 내용은 지워지지 않으므로, 같은 프롬프트로 두 방식을 비교할 수 있습니다.

| | 박스 | 마스크 |
|---|---|---|
| **모양** | 색깔마다 네모 하나 | 자유롭게 |
| **겹친 곳** | 위에 쌓인 박스가 차지 | 칠한 색이 차지 |
| **맞는 구도** | 나란히 서기처럼 간단한 구도 | 그 밖의 대부분. 특히 손잡기, 포옹, 업기처럼 닿거나 겹치는 자세 |

![박스 탭](images/ui_box.webp)

*박스 탭에서 자동 박스로 세 사람을 나눈 모습*

### 그림 불러오기와 자동 박스

탭 위쪽의 버튼 세 개입니다.

- **빈 캔버스:** 깔아 둔 그림과 박스를 모두 지웁니다.
- **현재 이미지 불러오기:** 결과 창에서 보고 있는 이미지를 박스 뒤에 깔아, 그림을 보면서 위치를 맞출 수 있습니다. 이미지 파일이나 결과 이미지를 끌어다 놓아도 됩니다. 비율이 다르면 Width/Height도 그 이미지에 맞게 바뀌며, 큰 이미지는 생성하기 알맞은 크기로 줄여서 넣습니다. 이 그림은 참고용이며 생성에는 쓰이지 않습니다.
- **자동 박스:** 깔아 둔 그림, 없으면 현재 이미지에서 인물을 찾아 왼쪽부터 A, B, C… 박스를 만듭니다. 머리가 아래쪽에 있는 인물을 앞사람으로 보고 위에 쌓으므로, 다르면 순서를 바꿔 주세요. 나란히 떨어져 선 사람끼리는 박스가 겹치지 않게 두 몸 사이에서 나눕니다. 이미 만든 박스는 새 박스로 바뀝니다.

### 박스 편집하기

- **추가:** `+ A`를 누르면 빨간 A 박스가 생기고, 다시 누르면 사라집니다. **2명**, **3명**은 기존 박스를 지우고 똑같이 나눈 박스를 만듭니다.
- **가로/세로:** **↔ 가로** 버튼을 누르면 **↕ 세로**로 바뀌면서 좌우로 놓인 박스가 위아래로 놓입니다(왼쪽이 위로 갑니다). 다시 누르면 돌아옵니다. **2명**, **3명**, `+ A`도 이 방향을 따릅니다.
- **이동과 크기 조절:** 박스를 끌어서 옮기고, 변이나 모서리를 끌어 크기를 바꿉니다. 다른 박스나 화면 가장자리에 가까워지면 딱 붙습니다. 화살표 키로도 옮길 수 있습니다.
- **겹칠 때:** 겹친 곳은 위에 있는 박스가 가져갑니다. 박스를 고르고 **맨 앞으로**, **맨 뒤로**를 눌러 순서를 바꿉니다.
- **삭제:** 켜져 있는 A~F 버튼을 다시 누르거나, 박스의 `×` 또는 Delete 키를 누릅니다.
- **되돌리기:** Ctrl+Z로 되돌리고 Ctrl+Y로 다시 적용합니다. `↶`, `↷` 버튼도 같은 기능입니다.

![위아래로 놓은 박스](images/ui_box_vertical.webp)

*↕ 세로로 바꾸고 2명을 누른 모습*

**위아래 구도에서는 박스를 실제 머리 높이에 맞추고**, 공통 프롬프트에도 누구 머리가 위에 있고 누구 머리가 아래에 있는지 적어 주세요. 박스와 문장이 어긋나면 캐릭터가 뒤바뀌거나 특징이 섞이기 쉽습니다.

프롬프트에 적은 `M=C`의 위치가 켜진 탭에 없으면 탭 아래에 안내가 표시됩니다. 그대로 생성하면 해당 영역은 이미지 전체에 적용됩니다.

박스 위치는 이미지에 함께 저장되며, PNG Info로 불러오면 그때 사용한 탭이 자동으로 켜집니다.

## 마스크로 영역 지정하기

박스는 색깔마다 네모 하나라서, 두 사람이 업거나 안는 것처럼 몸이 얽힌 구도는 정확하게 나누기 어렵습니다.

이때는 **마스크** 탭을 활용하면 됩니다. **자동 마스크**로 그림 속 인물을 한 번에 칠하거나, 캔버스에 직접 색을 칠해 각 캐릭터가 위치할 영역을 자유롭게 지정할 수 있습니다.

![마스크 탭](images/ui_mask.webp)

*마스크 탭에서 자동 마스크로 업기 자세를 칠한 모습. 캔버스에 마우스를 올려 도구모음이 나타난 상태입니다.*

### 1. 캔버스 준비

| 버튼 | 하는 일 |
|---|---|
| **빈 캔버스** | 현재 Width/Height 크기의 흰 캔버스를 만듭니다. 처음부터 직접 칠할 때 사용합니다. |
| **현재 이미지 불러오기** | 결과 창에서 보고 있는 이미지를 캔버스에 깝니다. 그림을 보면서 칠할 때 사용합니다. |
| **자동 마스크** | 그림에서 인물을 찾아 색을 칠합니다. |

이미지 파일을 캔버스에 끌어다 놓아도 됩니다. 비율이 다르면 Width/Height도 그 이미지에 맞게 바뀝니다. 색을 칠해 두면 깔아 둔 그림은 참고용일 뿐이고, 생성에는 칠한 색만 쓰입니다. **아무 색도 칠하지 않고 그림만 깔아 두면 그림의 색을 영역으로 읽으므로 주의하세요.** 다른 프로그램에서 A~F 색으로 만든 마스크 그림을 그대로 쓸 때는 이 방식이 편리합니다. 세 버튼 모두 **이미 칠해 둔 색을 지우고 새로 시작**합니다.

### 2. 자동 마스크로 칠하기

자동 마스크는 다음 순서로 사용합니다.

1. 원하는 구도의 그림을 준비합니다. 한 장 생성해도 되고, 가지고 있는 그림을 캔버스에 끌어다 놓아도 됩니다. 캐릭터가 섞여 나온 그림이라도 자세와 위치만 맞으면 됩니다.
2. **자동 마스크**를 누릅니다. 캔버스에 깔린 그림에서, 없으면 결과 창의 현재 이미지에서 인물을 찾아 **왼쪽부터 A, B, C…** 순서로 칠합니다. 최대 6명까지 칠합니다.
3. 잘못 칠한 곳을 붓과 지우개로 다듬습니다.
4. 프롬프트의 `M=A`, `M=B`를 왼쪽 인물부터 순서대로 맞추고, **마스크 탭을 켜 둔 채로** 생성합니다.

알아 두면 좋은 동작은 다음과 같습니다.

- **넉넉한 머리 둘레:** 새 그림에서는 사람이 조금씩 움직이므로 머리 둘레를 일부러 넉넉하게 칠합니다.
- **뒷모습:** 얼굴이 보이지 않는 인물도 머리나 몸으로 찾습니다.
- **배경 인물:** 주인공보다 얼굴이 훨씬 작은 배경 인물은 칠하지 않습니다.
- **업기:** 두 명이 업고 업힌 자세면 가운데 몸통은 얼굴이 더 낮은 앞사람에게 줍니다.

다음과 같은 그림은 결과를 꼭 확인해 주세요.

- **업기, 무릎베개, 목말처럼 몸이 얽힌 자세:** 다리나 몸통 일부가 상대방 색으로 칠해질 수 있습니다.
- **머리가 완전히 가려진 인물:** 빠지거나 다른 사람과 합쳐질 수 있습니다.
- **배경의 잔상처럼 흐릿한 인물:** 사람으로 잘못 잡힐 수 있습니다.

자동 마스크와 자동 박스는 처음 한 번 준비가 필요합니다.

- **인식 모델:** 애니메이션용 모델을 사용합니다. 처음 누를 때 필요한 모델을 원래 배포처에서 받아 `models/` 폴더에 저장합니다(모두 합쳐 약 175MB, 인터넷 연결 필요). 출처와 라이선스는 [models/LICENSES.md](models/LICENSES.md)에 있습니다. 받지 못하면 ADetailer의 얼굴·인물 모델(`models/adetailer`)을 대신 사용합니다.
- **ultralytics 패키지:** Forge를 시작할 때 없으면 자동으로 설치합니다. 그래서 설치나 업데이트 후 첫 시작이 조금 오래 걸릴 수 있습니다. `--skip-install`을 쓰고 있다면 한 번 빼고 시작해 주세요.
- **SAM 2.1:** 여러 명이 엉켜 있으면 `sam2.1_t.pt`로 사람마다 몸을 따로 오려 냅니다. 이 모델이 없어도 동작하지만, 몸이 섞인 그림에서 덜 정확합니다.
- **속도:** RTX 3060에서 자동 마스크는 1초 안팎, 자동 박스는 0.1초 정도 걸립니다. 모델을 불러오는 첫 번째는 더 걸립니다.

### 3. 직접 칠하고 다듬기

캔버스에 마우스를 올리면 왼쪽 위에 도구모음이 나타납니다. 여기서 색을 고르고 캐릭터를 배치할 위치를 칠합니다.

| 색 | 빨강 | 파랑 | 초록 | 노랑 | 하늘색 | 보라색 |
|---|---|---|---|---|---|---|
| **영역** | A | B | C | D | E | F |

- **지우개:** 색 옆의 지우개를 고르거나, Shift 키를 누른 채로 칠하면 지워집니다.
- **붓 크기:** **Brush Width**로 조절합니다.
- **되돌리기:** `↩️`, `↪️` 버튼이나 Ctrl+Z, Ctrl+Y를 사용합니다.
- **전부 지우기:** `🔄`는 칠한 색만 지우고, `🗑️`는 깔아 둔 그림까지 지웁니다.
- **크게 보기:** `⛶`를 누르면 캔버스가 커집니다. 세밀하게 칠할 때 편합니다.

### 4. 프롬프트와 마스크 연결

마스크에 색상을 지정했다면 프롬프트에서 `M=A`, `M=B`와 같은 옵션을 사용해 각 영역을 연결합니다.

```text
<rgn M=A> <lora:A:1> ...A 캐릭터... </rgn>
<rgn M=B> <lora:B:1> ...B 캐릭터... </rgn>
```

이렇게 설정하면 A 색상으로 칠한 영역에는 A 캐릭터의 프롬프트와 LoRA가 적용되고, B 색상으로 칠한 영역에는 B 캐릭터의 프롬프트와 LoRA가 적용됩니다.

### 마스크 작성 시 참고 사항

마스크를 작성할 때는 단순히 캐릭터의 위치만 구분하는 것이 아니라, 실제 생성될 신체 영역과 주변 공간까지 고려하는 것이 중요합니다.

- **얼굴과 신체 영역:** 얼굴, 머리카락, 몸통은 영역 경계에 걸리지 않도록 여유 있게 칠하는 것이 좋습니다. 얼굴이 다른 캐릭터의 영역과 겹치면 외형이나 머리색이 섞일 가능성이 높아집니다.
- **상호작용 영역:** 손이 닿는 부분이나 두 캐릭터 사이의 공간은 가능한 한 비워 두는 것이 좋습니다. 공통 영역에서는 공통 프롬프트의 영향을 받기 때문에 손이나 팔이 자연스럽게 연결될 여지가 생깁니다.
- **캐릭터 크기:** 마스크를 칠한 영역의 크기와 위치가 캐릭터의 배치에 영향을 줍니다. 키 차이를 표현하려면 작은 캐릭터의 영역을 상대적으로 낮고 작게 지정할 수 있습니다.
- **구도와 마스크의 일치:** 프롬프트에 작성한 `dutch angle`, `lying` 등의 구도 태그와 실제 마스크 배치가 서로 일치해야 합니다. 두 설정이 어긋나면 의도한 자세가 제대로 구현되지 않을 수 있습니다.
- **영역 개수:** 영역을 지나치게 많이 나누면 각 영역의 프롬프트가 충분한 영향력을 발휘하지 못할 수 있습니다. 일반적으로 2~3명의 캐릭터를 구성할 때 안정적인 결과를 얻기 쉽습니다.

## 겹치는 캐릭터 배치하기

몸이 겹치는 구도에는 마스크를 권합니다. 특히 업기나 안기는 한 사람의 몸이 네모 하나로 나뉘지 않으므로 마스크를 쓰세요.

박스로 할 때는 **뒷사람 박스를 크게 깔고, 그 위에 앞사람 박스를 올리세요.** 겹친 곳은 위에 있는 박스의 캐릭터가 차지하므로 두 캐릭터의 특징이 덜 섞입니다.

앞뒤 관계와 자세 자체는 공통 프롬프트가 정합니다. `the blonde girl stands behind the red-haired girl`처럼 누가 앞에 있는지 함께 적어 주세요.

박스 대신 `RW`/`RH`로 영역을 적을 때는 `Z` 값이 같은 역할을 합니다. 값이 큰 영역이 겹친 곳을 가져갑니다.

```text
<rgn RW=0@0.65 Z=1> 앞사람 </rgn>
<rgn RW=0.35@1 Z=0> 뒷사람 </rgn>
```

프롬프트에 `Z`를 하나라도 적으면 박스를 쌓은 순서 대신 적은 값을 사용합니다. 마스크는 한 곳에 한 색만 칠해지므로 `Z`가 필요 없습니다.

## 프롬프트 작성 요령

Regional Attention을 사용할 때는 공통 프롬프트와 영역별 프롬프트의 역할을 구분하는 것이 중요합니다.

공통 프롬프트는 모든 영역에 영향을 주기 때문에 캐릭터들이 함께 수행하는 동작이나 전체적인 배경, 구도 등을 작성하는 데 적합합니다.

반면 영역별 프롬프트에는 해당 캐릭터만의 외형, 의상, 표정, 개별 동작 등을 작성하는 것이 좋습니다.

| 프롬프트 위치 | 작성할 내용 |
|---|---|
| 공통 프롬프트 | 두 캐릭터가 함께 수행하는 동작(`hug`, `kiss`, `cheek-to-cheek`), 배경, 전체 구도, 캐릭터 간 관계를 설명하는 문장 |
| 각 영역 | 캐릭터의 외형, 캐릭터별 LoRA, 의상, 표정, 개별적으로 수행하는 동작 |

예를 들어 `arms around waist`와 같은 동작 태그를 공통 프롬프트에 작성하면 두 캐릭터 모두 해당 동작의 영향을 받을 수 있습니다. 이 경우 누가 상대방을 안는지 명확하게 구분되지 않을 수 있습니다.

따라서 안는 동작은 실제로 상대방을 안는 캐릭터의 영역에 작성하고, 공통 프롬프트에는 두 캐릭터가 포옹하고 있다는 전체적인 상황을 설명하는 것이 좋습니다.

추가로 다음 사항도 참고하면 좋습니다.

- **`solo` 태그 사용 주의:** 영역 내부에 `solo`를 작성하면 해당 캐릭터를 단독으로 생성하려는 방향으로 유도할 수 있습니다. 여러 캐릭터가 함께 등장하는 장면에서는 사용하지 않는 것이 좋습니다. 반면 `1girl`은 각 영역의 캐릭터를 개별적으로 설명하는 용도로 사용할 수 있습니다.
- **상반신 구도에서 RH 사용:** 상반신 중심의 구도에서 `RH`를 이용해 영역의 아래쪽을 지나치게 제한하면 팔이나 허리 등이 영역 밖으로 벗어날 수 있습니다. 이로 인해 캐릭터의 자세가 부자연스러워질 수 있으므로 주의해야 합니다.
- **손잡기와 같은 중앙 상호작용:** 두 캐릭터의 손이 화면 중앙에서 만나는 구도라면 영역을 정확히 절반으로 나누기보다 중앙에 약간의 여백을 두는 편이 좋습니다. 예를 들어 다음과 같이 설정할 수 있습니다.

```text
<rgn RW=0@0.45> 왼쪽 캐릭터 </rgn>
<rgn RW=0.55@1> 오른쪽 캐릭터 </rgn>
```

이렇게 중앙을 비워 두면 손이 만나는 부분이 특정 캐릭터의 영역에 과도하게 종속되는 현상을 줄일 수 있습니다.

## 생성 예제

아래 예제는 Regional Attention의 주요 기능을 확인하기 위해 작성한 프롬프트입니다.

생성 환경은 다음과 같습니다.

- 샘플러: ER SDE
- 스케줄러: Beta
- Steps: 30
- CFG: 4
- 공통 비율: 0.2
- 경계 부드럽게: 0.03

**네거티브 프롬프트**

```text
worst quality, low quality, bad anatomy, bad hands, extra fingers, blurry, watermark, text, nsfw, cleavage
```

### 1. 기본 2인 구도

![기본 2인](images/01_basic.webp)

가장 기본적인 좌우 분할 예제입니다.

공통 프롬프트에서 인원수, 배경, 구도 등을 지정하고 각 영역에서 캐릭터의 외형과 의상을 개별적으로 설명합니다.

```text
masterpiece, best quality, 2girls, side by side, standing, looking at viewer, smile, cafe, indoors, upper body, medium breasts,
<rgn RW=0@0.5> On the left is a girl with long silver hair, red eyes and a black hair ribbon, wearing a black gothic dress with frills. </rgn>
<rgn RW=0.5@1> On the right is a girl with short orange hair, green eyes and a hairclip, wearing a yellow hoodie. </rgn>
```

### 2. 3인 구도

![3인](images/02_three.webp)

세 개의 영역을 사용하면 한 장의 이미지 안에 서로 다른 세 캐릭터를 배치할 수 있습니다.

각 영역의 범위를 나누어 캐릭터별 외형과 의상을 지정하는 방식은 2인 구도와 동일합니다.

```text
masterpiece, best quality, 3girls, standing in a row, looking at viewer, white background, simple background, upper body
<rgn RW=0@0.33> 1girl, long black hair, blue eyes, glasses, school uniform, serafuku </rgn>
<rgn RW=0.34@0.66> 1girl, pink twintails, purple eyes, maid, maid headdress, black maid dress, white apron </rgn>
<rgn RW=0.67@1> 1girl, blonde hair, short hair, yellow eyes, white lab coat, black turtleneck </rgn>
```

다만 `maid`처럼 특정 의상이나 콘셉트를 강하게 나타내는 태그는 인접한 영역에 영향을 줄 수 있습니다.

캐릭터의 특징이 주변 영역으로 번진다면 해당 태그를 제거하거나 `black maid dress`, `white apron`처럼 구체적인 의상 태그만 남겨 결과를 비교해 보는 것이 좋습니다.

### 3. 뒤에서 안기

![뒤에서 안기](images/03_hug.webp)

두 캐릭터가 서로 상호작용하는 구도에서는 공통 프롬프트와 영역별 프롬프트의 역할을 구분하는 것이 중요합니다.

이 예제에서는 공통 프롬프트에서 포옹 상황과 전체적인 구도를 설명하고, 실제로 상대방을 안는 동작은 은발 캐릭터의 영역에만 작성했습니다.

```text
masterpiece, best quality, 2girls, hug, from side, upper body, sunset, outdoors,
the silver-haired girl hugs the orange-haired girl from behind
<rgn RW=0@0.55> 1girl, long silver hair, red eyes, black gothic dress, arms around waist, eyes closed </rgn>
<rgn RW=0.45@1> 1girl, short orange hair, green eyes, yellow hoodie, surprised, blush, open mouth </rgn>
```

이처럼 동작을 수행하는 캐릭터의 영역에만 관련 태그를 작성하면 각자의 역할을 구분하는 데 도움이 됩니다.

### 4. 마스크를 활용한 위아래 배치

| 마스크 | 생성 결과 |
|---|---|
| ![마스크](images/04_mask_canvas.png) | ![침대 위](images/04_mask.webp) |

사각형 영역 분할 대신 마스크를 사용하면 캐릭터의 위치와 크기를 보다 자유롭게 지정할 수 있습니다.

이번 예제에서는 두 캐릭터가 침대 위에 서로 겹쳐 누워 있는 구도를 구현했습니다.

```text
masterpiece, best quality, 2girls, dutch angle, lying on bed, from above, bedroom,
the silver-haired girl is on top of the orange-haired girl
<rgn M=A> 1girl, long silver hair, red eyes, black gothic dress, smile </rgn>
<rgn M=B> 1girl, short orange hair, green eyes, yellow hoodie, lying, on back, blush </rgn>
```

마스크를 사용하면 단순한 좌우 배치에서 벗어나 캐릭터의 높이와 크기, 위치를 구체적으로 지정할 수 있다는 장점이 있습니다.

### 5. 겹친 영역의 순서 바꾸기

| 은발 캐릭터 `Z=1` | 주황 머리 캐릭터 `Z=1` |
|---|---|
| ![Z 1](images/05_z1.webp) | ![Z 2](images/05_z2.webp) |

이번에는 동일한 프롬프트에서 Z 값만 서로 바꾸어 생성 결과를 비교했습니다.

```text
masterpiece, best quality, 2girls, one girl in front of the other, looking at viewer, street, upper body
<rgn RW=0@0.65 Z=1> 1girl, long silver hair, red eyes, black gothic dress </rgn>
<rgn RW=0.35@1 Z=0> 1girl, short orange hair, green eyes, yellow hoodie </rgn>
```

왼쪽 이미지는 은발 캐릭터에 `Z=1`을 적용했고, 오른쪽 이미지는 주황 머리 캐릭터에 `Z=1`을 적용했습니다.

이처럼 다른 설정은 유지한 채 Z 값만 변경하면 겹친 곳을 누가 차지하는지 비교할 수 있습니다.

### 6. 캐릭터 LoRA 2개 적용

![카나 × 니노](images/06_lora.webp)

Regional Attention을 활용하면 서로 다른 캐릭터 LoRA를 하나의 이미지에 함께 적용할 수 있습니다.

이번 예제에서는 머리색이 비슷한 두 캐릭터가 볼을 맞대는 장면을 생성했습니다. 각 캐릭터의 LoRA와 외형 정보를 별도의 영역에 배치해 특징이 서로 섞이지 않도록 구성했습니다.

```text
masterpiece, best quality, 2girls, cheek-to-cheek, cheek press, heads together, looking at viewer, close-up, upper body, school hallway, indoors, sunlight,
the red-haired girl and the pink-haired girl press their cheeks together
<rgn RW=0@0.52> <lora:kana_arima_anima_xipa:1.1> @kana_arima, arima kana, 1girl, red hair, red eyes, short hair, bob cut, inverted bob, blunt bangs, no pupils, @kana_uniform, school uniform, blue jacket, ribbon, blush, nervous smile </rgn>
<rgn RW=0.48@1> <lora:Gotoubun-Nakano-Nino-Anima-3:1.1> Gotoubun-Nakano-Nino-Short, 1girl, magenta-pink bob haircut, blunt bangs, black butterfly hair ribbons, blue eyes, charcoal-grey blazer, white shirt, grin, peace sign </rgn>
```

두 캐릭터의 영역이 일부 겹치도록 설정했지만 얼굴과 머리 장식, 의상 등의 특징은 각 캐릭터에 맞게 유지되었습니다.

특히 일반적인 방식으로 두 개의 캐릭터 LoRA를 함께 적용했을 때 발생할 수 있는 외형 혼합 문제를 영역별 적용으로 줄일 수 있다는 점을 확인할 수 있습니다.

### 7. 마스크와 캐릭터 LoRA 조합

| 마스크 | 생성 결과 |
|---|---|
| ![마스크](images/07_mask_lora_canvas.png) | ![린 × 어린 린](images/07_mask_lora.webp) |

마스크와 캐릭터 LoRA를 함께 사용하면 서로 다른 크기의 캐릭터를 배치하는 것도 가능합니다.

이번 예제에서는 동일한 캐릭터의 일반 버전과 어린 버전 LoRA를 각각 적용하고, 머리를 쓰다듬는 장면을 구성했습니다.

```text
masterpiece, best quality, 2girls, height difference, headpat, standing, looking at another, smile, school courtyard, outdoors, cowboy shot, sunlight,
the tall girl on the left gently pats the head of the small girl on the right
<rgn M=A> <lora:Rin-vn-anima:1.1> rinvn, 1girl, black hair, aqua eyes, long hair, two side up, ribbon, red shirt, black skirt, pleated skirt, black thighhighs, zettai ryouiki, homurahara academy school uniform, gentle smile, arm up, hand on another's head </rgn>
<rgn M=B> <lora:Rin_Tohsaka_anima_v100:1.1> JSRin, tohsaka rin, 1girl, child, aged down, two side up, cross print red sweater, black pleated skirt, black thighhighs, looking up, blush, happy </rgn>
```

두 LoRA가 동일한 캐릭터를 기반으로 하고 있음에도 어린 버전의 특징인 십자가 무늬 스웨터가 해당 영역에만 표현되었습니다.

또한 파란색 영역을 상대적으로 작고 낮게 지정해 키 차이를 구현했으며, 두 캐릭터가 상호작용하는 손이 지나가는 중앙 부분은 마스크에서 제외했습니다.

이 예제처럼 마스크는 캐릭터의 위치뿐 아니라 크기 차이와 상호작용이 이루어지는 공간을 고려해 작성하는 것이 좋습니다.

### 8. 자동 박스 사용 예시

| 박스 | 생성 결과 |
|---|---|
| ![자동 박스](images/08_auto_box_boxes.webp) | ![나란히 선 세 명](images/08_auto_box.webp) |

나란히 서 있는 간단한 구도는 박스로 충분합니다. 2번 예제의 그림을 깔고 **자동 박스**를 눌러 만든 박스를 그대로 사용했습니다. 박스는 서로 겹치지 않고 사람 사이에서 나뉩니다.

공통 프롬프트에는 누가 왼쪽, 가운데, 오른쪽에 서는지 적어 박스 순서와 맞췄습니다.

```text
3girls, fully clothed, standing side by side, looking at viewer, upper body, amusement park, ferris wheel, blue sky, day, the red-haired girl stands on the left, the pink-haired girl stands in the middle, the blue-haired girl stands on the right, all three heads at the same height,
<rgn M=A> <lora:kana_arima_anima_xipa:1> @kana_arima, arima kana, 1girl, red hair, red eyes, short hair, bob cut, inverted bob, blunt bangs, no pupils, black beret, beige knit sweater, red plaid skirt, waving, open mouth, smile </rgn>
<rgn M=B> <lora:Gotoubun-Nakano-Nino-Anima-3:0.9> Gotoubun-Nakano-Nino-Short, 1girl, magenta-pink bob haircut, blunt bangs, two side up with black butterfly-wing hair ribbons, blue eyes, open grey cardigan, white collared shirt, light green pleated skirt, hands on own hips, smug, closed mouth </rgn>
<rgn M=C> <lora:hadou nejire timeskip_anima:0.9> nejiredrills, 1girl, blue eyes, blue hair, very long hair, hair drills, twin drills, white blouse, long navy blue skirt, holding ice cream cone, happy, smile </rgn>
```

### 9. 자동 마스크 사용 예시 1

| 마스크 | 생성 결과 |
|---|---|
| ![업기 마스크](images/08_piggyback_mask.webp) | ![업기](images/08_piggyback.webp) |

한 사람이 다른 사람을 업으면 두 몸이 앞뒤로 얽혀 네모로는 나눌 수 없습니다. 이 예제는 **자동 마스크**로 영역을 만들었습니다. 이렇게 나누면 앞사람의 슈트와 뒷사람의 교복이 섞이지 않습니다.

공통 프롬프트에는 누가 업는지뿐 아니라 **두 머리가 어디에 있는지**도 적었습니다. 마스크에 칠한 머리 위치와 맞아야 캐릭터가 뒤바뀌지 않습니다.

```text
2girls, fully clothed, piggyback, carrying person, street, sunset, outdoors, cowboy shot, the girl in front walks and carries the other girl on her back, the girl in front tilts her head to the left, the girl on her back leans in from the right with her arms around her neck and puts her face next to hers, a little higher
<rgn M=A> <lora:hadou nejire timeskip_anima:0.9> nejiredrills, 1girl, blue eyes, blue hair, very long hair, hair drills, twin drills, nejiresuit, bodysuit, superhero, walking, carrying another on back, smile </rgn>
<rgn M=B> <lora:kana_arima_anima_xipa:1> @kana_arima, arima kana, 1girl, red hair, red eyes, short hair, bob cut, inverted bob, blunt bangs, no pupils, @kana_uniform, school uniform, blue jacket, red bow, white collared shirt, grey pleated skirt, white socks, brown loafers, on another's back, arms around neck, blush, embarrassed </rgn>
```

### 10. 자동 마스크 사용 예시 2

| 마스크 | 생성 결과 |
|---|---|
| ![달리기 마스크](images/09_run_mask.webp) | ![손잡고 달리기](images/09_run.webp) |

이 예제도 **자동 마스크**를 사용했습니다. 앞사람 영역은 크고 뒷사람 영역은 작아 앞뒤 거리감이 살아납니다. 누가 앞에 있고 누가 손을 잡아끄는지는 공통 프롬프트에 문장으로 적었습니다.

```text
2girls, holding hands, running, from front, full body, cherry blossoms, petals, street, spring,
(both girls running toward the viewer:1.6), (the pink-haired girl with blue eyes on the right is on foreground and pulls the red-haired girl on the left grabbing hand in the distance:1.3),
<rgn M=A> <lora:kana_arima_anima_xipa:1> @kana_arima, arima kana, red hair, red eyes, short hair, bob cut, inverted bob, blunt bangs, no pupils, ribbon, black beret, off-shoulder knit sweater, plaid skirt, surprised, open mouth, sweatdrop, (facing viewer:1.3), from front, running towards viewer </rgn>
<rgn M=B> <lora:Gotoubun-Nakano-Nino-Anima-3:0.9> Gotoubun-Nakano-Nino-Short, magenta-pink bob haircut, blunt bangs, two side up with black butterfly-wing hair ribbons, blue eyes, open grey cardigan over grey blazer with white trim, untucked white collared shirt, light green pleated miniskirt, open mouth, smile, running towards viewer </rgn>
```

8~10번은 앞의 예제와 설정이 다릅니다. 공통 비율 0.15, 경계 부드럽게 0.02(기본값)로 생성한 뒤(8번은 1216x832, 9번과 10번은 832x1216) Hires. fix로 1.5배 키웠습니다. 품질·작가·체형 태그와 화풍 LoRA, 네거티브 프롬프트는 위 프롬프트에서 생략했으므로, 그대로 넣으면 그림체가 다르게 나옵니다.

## 알아 둘 점

Regional Attention을 사용할 때는 다른 확장 프로그램이나 생성 설정과의 호환성도 고려해야 합니다.

- **다른 영역 분할 확장 프로그램과의 충돌:** Regional Prompter 등 다른 영역 분할 확장 프로그램과 동시에 활성화하면 정상적으로 동작하지 않을 수 있으므로 함께 사용하지 않는 것을 권장합니다.
- **프롬프트 전환 문법:** 영역 내부에서는 `[a:b:0.5]`와 같은 프롬프트 전환 문법을 사용할 수 없습니다.
- **배치 크기 설정:** Batch size를 2 이상으로 설정하고 각 이미지마다 서로 다른 영역 구성을 사용하면 LoRA 적용이 첫 번째 이미지의 영역 구성을 기준으로 처리될 수 있습니다.
- **마스크 저장 품질:** 마스크는 이미지에 축소된 형태로 저장되기 때문에 PNG Info를 통해 다시 불러오면 원본보다 경계가 다소 거칠어질 수 있습니다.
- **정상 작동 여부 확인:** 확장 프로그램이 정상적으로 영역을 인식하면 콘솔에 다음 메시지가 출력됩니다.

```text
[Regional Attn] N region(s) active
```

여기서 `N`은 현재 활성화된 영역의 개수를 의미합니다.

## 삭제

확장 프로그램을 제거하려면 Forge 설치 경로의 다음 폴더를 삭제하면 됩니다.

```text
extensions/anima_regional_attention
```

폴더를 삭제한 다음 Forge를 재시작하면 확장 프로그램이 제거됩니다.
