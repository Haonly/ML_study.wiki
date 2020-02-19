# Pandas
Pandas는 데이터 분석 및 모델링에 중요한 라이브러리이며 TensorFlow 코딩에 널리 사용됩니다.

***

기본적으로 Pandas API를 가져와서 API 버전을 출력하는 코드입니다.
```python
from __future__ import print_function

import pandas as pd
pd.__version__
```

***

Pandas의 기본 데이터 구조는 두 가지 클래스로 구현됩니다.

* DataFrame은 행 및 이름 지정된 열이 포함된 관계형 데이터 테이블이라고 생각할 수 있습니다.
* Series는 하나의 열입니다. DataFrame에는 하나 이상의 Series와 각 Series의 이름이 포함됩니다.