# 기록된 센서 입력 검사

`recorded_sensor_quality.assess`는 개발자가 짝지어 전달한 RGB 한 장, 자세 표본 한 개, 고도 표본 한 개를 검사한다. 선택 입력인 깊이 영상에서 문제가 발견되면 필수 입력 세 개만 사용할 수 있는지 결과에 표시한다. 판정 범위는 기록의 형식, 시간 일치, 선언된 메타데이터, 깊이값의 유효 비율이다. 이 결과로 지형의 적합성이나 착륙 안전성을 판단할 수 없다.

## 설치와 실행

Python 3.11 이상에서 저장소 루트를 작업 디렉터리로 사용한다. 아래 명령은 가상환경을 만들고 로컬 패키지와 의존성인 NumPy 1.26 이상을 설치한다. PX4와 OpenCV 설치는 필요 없다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

아래 예제는 깊이 픽셀 네 개 중 세 개가 유효하고 자세 표본이 허용 시간차의 경계에 있는 경우다. 깊이를 생략한 두 번째 호출에서는 같은 필수 입력을 계속 사용할 수 있다.

```python
import numpy as np
from recorded_sensor_quality import (
    AltitudeSample, AttitudeSample, DepthFrame, Issue, Limits, Mode,
    Reason, RgbFrame, Sensor, Timestamp, assess,
)

t = Timestamp(1_000_000_000, "recording-A/clock-0")
rgb = RgbFrame(t, np.zeros((2, 2, 3), dtype=np.uint8))
attitude = AttitudeSample(Timestamp(t.ns + 1_000_000, t.timebase),
                          0.0, 0.0, 0.0, "body-relative-to-NED")
altitude = AltitudeSample(t, 4.0, "recording-origin")
depth = DepthFrame(t, np.array([[3.0, np.nan], [4.0, 4.0]]), registered_to_rgb=True)
limits = Limits(attitude_skew_ns=1_000_000, altitude_skew_ns=0,
                depth_skew_ns=0, min_depth_coverage=0.75)

report = assess(rgb, attitude, altitude, limits, depth)
assert report.mode == Mode.RGB_DEPTH and report.depth_coverage == 0.75
report = assess(rgb, attitude, altitude, limits)
assert report.mode == Mode.RGB_ONLY
assert Issue(Sensor.DEPTH, Reason.MISSING) in report.issues
```

## 입력 규약

| 입력 | 단위와 검사 기준 |
| --- | --- |
| RGB | 높이와 너비가 양수인 `H × W × 3` NumPy `uint8` 배열. 호출자가 RGB 채널 순서로 제공한다. |
| 자세 | 롤·피치·요는 라디안 단위의 유한한 수다. `reference`에 기준 좌표계를 기록한다. |
| 고도 | 미터 단위의 유한한 수다. `datum`에 고도의 기준면을 기록한다. 기준면 아래의 음수도 허용한다. |
| 시각 | 각 입력의 `Timestamp(ns, timebase)`는 취득 시각을 0 이상의 정수 나노초와 시간축 식별자로 표현한다. 각 표본의 시간축 식별자가 RGB와 같아야 한다. |
| 깊이 | 미터 단위의 `H × W` 부동소수점 NumPy 배열. 호출자가 RGB 픽셀에 맞춰 정합을 완료하고 `registered_to_rgb=True`를 지정한다. RGB와 크기가 같아야 한다. |

시간차는 RGB 취득 시각을 기준으로 앞뒤 모두 허용한다. 절댓값이 해당 입력의 `*_skew_ns` 이하면 통과한다. 한도가 0이면 시각이 정확히 같아야 한다. 깊이 유효 비율은 **유한한 양수 픽셀 수 / 전체 깊이 픽셀 수**다. 이 비율이 `min_depth_coverage`와 같거나 크면 통과한다. 시간차 한도는 0 이상의 정수, 유효 비율 한도는 0 초과 1 이하이며 잘못된 한도로 `Limits`를 생성하면 `ValueError`가 발생한다.

## 결과 해석

| `QualityReport.mode` | 의미 |
| --- | --- |
| `Mode.REJECTED` | RGB·자세·고도 중 하나 이상이 누락되었거나 검사에 실패했다. |
| `Mode.RGB_ONLY` | 세 필수 입력이 통과했다. 깊이는 누락되었거나 검사에 실패했다. |
| `Mode.RGB_DEPTH` | 필수 입력과 깊이가 모두 통과했다. |

`issues`는 센서와 사유를 짝지은 `Issue`의 튜플이다. 깊이가 없을 때도 `Issue(Sensor.DEPTH, Reason.MISSING)`이 들어가므로 필수 입력의 사용 가능 여부는 `mode`로 확인한다. `depth_coverage`는 산출 가능한 경우의 비율이다. 시각이나 정합 선언에 문제가 있어도 비율이 제공될 수 있다. 깊이 누락, 잘못된 배열 형식 또는 확인된 RGB 크기와의 불일치로 계산할 수 없으면 `None`이다.

## 호출자가 확인할 사항

시간축 식별자는 같은 시계·원점·리셋 구간을 뜻해야 한다. 호출자가 표본을 선택하고 장치별 시각을 공통 시간축으로 변환한다. 함수는 한 묶음씩 독립적으로 검사하므로 기록 전체의 시각 역행, 표본 선택 오류, 시계 드리프트는 따로 확인해야 한다. 좌표계·기준면 식별자는 비어 있는지만 검사한다. 실제 축 방향, 보정 정확도, 픽셀 정합 정확도와 센서 측정 오차는 이 검사로 검증되지 않는다. 예제의 시간차와 비율은 합성 입력의 경계값이며 실제 장비의 성능 기준은 별도 검증이 필요하다.
