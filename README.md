# KSC 2026 · GraphCoT 실습

**[브라우저에서 바로 실습하기 →](https://tteon.github.io/KSC2026-tutorial/)**

로그인이나 설치 없이 시작할 수 있습니다. 링크를 열면 미리 측정한 결과가 자동으로 로드됩니다. 참가자의 컴퓨터에서 모델을 실행하거나 실제 계좌를 조회하지 않습니다.

**같은 질문인데 왜 그래프를 조회하는 시간이 달라질까요?** 병목 지도에서 개인 계좌와 거래소·PG 정산 계좌를 경유한 경우를 비교해 보세요. 조합 카드를 열고 ‘에이전트 흐름’에서 사용자 질문이 어떤 도구 호출과 Cypher 조회로 이어졌는지 확인한 뒤, 다음 턴의 입력 처리 시간을 비교해 보세요.

| 준비한 장비 | 시작하는 방법 | 확인할 수 있는 것 |
|---|---|---|
| 웹 브라우저 | [실습 탐색기 열기](https://tteon.github.io/KSC2026-tutorial/) | 에이전트 흐름, 워커 배정, GPU 활동과 예열을 뺀 지연 분포 |
| Windows, macOS, Linux와 Python 3.11 이상 | `python lab.py replay` | 기존 132라운드에서 타임라인과 통계 재계산 |
| CPU와 Neo4j | `python lab.py run --out runs/local` | 실제 그래프 조회와 도구 연결을 고정 경로로 점검 |
| 도구 호출 모델 엔드포인트 | `--engine chat` | 새 모델이 선택한 도구와 DB 시간 |
| 전용 GPU 3장과 기준 vLLM | `--engine reference` | 같은 요청 순서, 캐시 초기화, 워커 배정과 전용 지표로 새 측정 |

![동일 질문과 출발 계좌가 다른 질문의 캐시 재사용 비교](reference/workers.png)

## 1. 설치 없이 수치 재현

저장소 루트에서 실행합니다. Windows에서는 `python` 대신 `py -3`을 쓸 수 있습니다.

```sh
git clone https://github.com/tteon/KSC2026-tutorial.git
cd KSC2026-tutorial
python lab.py replay
python lab.py plan
python -m unittest discover -s tests
```

성공하면 `PASS | 33 conditions | 309 measured + 103 warm-ups | 7 null Bolt intervals`가 표시됩니다. [실제 순서](reference/schedule.json)와 [상대 시각](reference/timing.jsonl)에서 span을 만들고, [data.json](data.json)의 동기화된 GPU 표본을 결합합니다. 33개 조건의 모든 집계값을 대조한 후 `out/summary.csv`와 `out/summary.json`을 씁니다. 기존 288개 대화, Thinking 비교, 설명용 예시는 탐색기에 별도로 보존하며 이 309개에 포함하지 않습니다. 브라우저에서 이전 288건의 비교 차트를 그릴 때 ECharts CDN 연결이 필요합니다. Python 재계산은 표준 라이브러리만 사용합니다.

원본과 같은 다섯 표가 필요하면 가상 환경에서 다음 명령을 실행하세요. 가상 환경 활성화는 macOS와 Linux에서 `source .venv/bin/activate`, Windows PowerShell에서 `.venv\Scripts\Activate.ps1`입니다.

```sh
python -m venv .venv
# Activate the environment first.
python -m pip install -r requirements-parquet.txt
python lab.py replay --parquet
```

`runs`, `spans`, `vllm_metrics`, `gpu_metrics`, `bolt_probe`가 각각 Parquet 파일로 생성됩니다. 같은 round_id의 GPU와 서버 표본은 여러 대화에 연결되어 있으므로 한 번만 집계합니다. 예열은 round_id가 `-r0`으로 끝납니다. 원본 시각은 각 라운드 시작 기준 ns입니다. 서버 시간의 초과분이 1ms 이내일 때는 Bolt 차감값만 null로 남기고 대화를 집계합니다. 더 큰 초과는 실패입니다.

## 2. 실제 Neo4j로 실행

가상 환경에서 `python -m pip install -r requirements.txt`를 실행합니다. 격리된 일회용 DB만 사용합니다. 기존 DB 주소나 계정은 받지 않습니다.

* macOS 또는 Linux에서는 JDK 21의 루트를 `JAVA_HOME`에, [Neo4j Community 5.26.32](https://neo4j.com/deployment-center/#community)의 bin과 lib가 보이는 디렉터리를 `NEO4J_HOME`에 지정합니다. 하네스가 임시 디렉터리에 별도 DB를 기동하고 종료합니다.
* Docker 사용 시 아래 각 명령 끝에 `--docker`를 붙입니다. Docker Desktop 또는 로컬 Docker 엔진과 해당 CPU 아키텍처용 `neo4j:5.26.32-community` 이미지가 필요합니다. 임시 DB는 인증 없이 로컬 루프백에만 열리므로 개인 실습 장비에서 사용하세요.

```sh
python lab.py graph --out runs/db
python lab.py graph --campaign revision --all-degrees --out runs/check-windows
python lab.py run --out runs/local
python lab.py run --campaign revision --cell F-100000-D-1-sync-pinned-fallback --out runs/detail
```

출력 디렉터리는 매번 새 이름을 지정하세요. 기본 실행은 차수 1,000에서 도구를 코드로 선택하고 실제 Cypher를 수행합니다. 이 경로에는 추론 시간이 없습니다. 대화 한 건을 예열한 뒤 세 건을 기록합니다. DB와 모델을 연결할 때도 같은 경로와 인자를 검사합니다.

1. `page`로 출발 계좌의 송금 16개를 읽고 999번으로 보낸 거래를 찾습니다.
2. `trace_payments(event)`로 그 뒤의 1~2홉을 시간 순으로 추적합니다. 기준 그래프의 999번은 1천·1만·10만 건을 보내고 각 수취인은 4건씩 보냅니다. 같은 시각에는 거래 번호를 사용합니다. 앞 1,024개에서 998번에 도달했는지 C는 집계로, D는 상세 내역으로 확인합니다.
3. `finish`로 판정을 반환합니다. 실행한 Cypher는 모델이 고른 함수와 인자를 받아 하네스가 조립합니다.

[데이터 생성기와 Cypher](protocol.py)의 시드는 21214100입니다. 기준 캠페인은 전체 조회, 고정 창, 사전 집계를 비교합니다. 사전 집계는 거래를 미리 알고 저장한 결과이며 비용은 precompute.json에 별도 기록합니다. 추가 캠페인은 계좌 1~4를 구분하고, 후보가 부족할 때만 창을 두 배로 늘립니다. 512ms로 시작하는 별도 DB 검사에서 412 → 924 → 1,024개를 확인합니다. 대화 측정은 2,048ms로 시작합니다. DB 힙은 초기 256MiB, 최대 512MiB, 페이지 캐시는 64MiB, 요청 쿼리 제한은 4초, 드라이버 연결 풀은 4개입니다.

## 3. 장비에 맞는 모델 사용

```sh
python lab.py run --engine chat --model YOUR_MODEL --endpoint http://127.0.0.1:8000 --out runs/chat
```

서버는 OpenAI 형식의 스트리밍 chat completions, 도구 자동 선택, usage 전송을 지원해야 합니다. 주소에 /v1을 붙이지 않습니다. 키가 필요한 경우 환경 변수 `MODEL_API_KEY`를 사용하세요. 이 모드는 동시 1명만 지원합니다. 엔진 전용 지표는 추정하지 않습니다. 모델의 도구 선택이 달라지면 실패로 남기고 재시도하지 않습니다. `rounds.jsonl`은 실측 시간, `messages.jsonl`은 사용자 문장·구조화한 도구 호출·Cypher·도구 응답을 담습니다. 공개 데이터에는 원시 생성 텍스트, 추론 원문, 요청 식별자, 토큰 ID 배열이 없습니다.

## 4. 세 GPU에서 원래 배정 실험 반복

기준 장비는 NVIDIA B200 3장입니다. [DeepSeek V4.1 Flash 1214 고정 리비전](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)의 로컬 경로를 MODEL_PATH에 지정하고 vLLM 0.34.0 환경에서 `bash serve-reference.sh`를 실행합니다. [실행 인자](serve-reference.sh)는 DP 3, TP 1, EP, CPU Engram, 워커별 FP8 KV 1GiB, 비동기 스케줄링, Python 프런트엔드입니다. 다른 터미널에서 실습 환경을 활성화합니다.

**전용 서버에서만** 실행하세요. `--exclusive`는 각 라운드 전 서버 전체 prefix cache 초기화를 명시적으로 허용합니다. 모델 서버 종료나 교체는 수행하지 않습니다. 실제 지연과 캐시 적중은 장비·부하·서비스 빌드에 따라 달라집니다.

```sh
python lab.py run --engine reference --exclusive --out runs/one
python lab.py run --engine reference --exclusive --campaign original --full --dcgm --parquet --out runs/original
python lab.py run --engine reference --exclusive --campaign revision --full --dcgm --parquet --out runs/revision
```

* `--full`은 각각 308개와 104개 대화에 해당합니다. 선택한 조건만 실행하려면 `--full` 대신 `python lab.py plan`의 `--cell` 값과 해당 `--campaign`을 지정하세요. 선택 실행에서는 필요한 차수만 적재합니다.
* 서버는 요청별 timing, 토큰 ID, prefix hit 수, DP rank 헤더, /metrics, /reset_prefix_cache를 제공해야 합니다. DeepSeek는 Thinking OFF, 온도 0, seed 42, 최대 출력 192토큰입니다. 250ms 엔진 지표, 1초 Bolt probe, 선택 시 로컬 DCGM 1002 약 100ms를 기록합니다. `--dcgm`은 같은 호스트에서 DCGM 서비스와 pydcgm 바인딩이 필요합니다. 생략하면 GPU 관측치는 비워 둡니다.
* 대화별로 0번 고정, 요청마다 순환, 대화 ID 해시 고정을 비교합니다. 타이밍에 따라 순환 경로도 달라집니다. 전용 모드에서 캐시 재사용, Prefill과 E2E는 대화별 합의 중앙값입니다. 세 GPU 모두 SM 활동이 5% 이하인 관측 창을 겹쳐 저활동 시간을 구합니다. GPU별 경계가 모두 조회 안에 들어가야 조회 중 저활동으로 집계합니다.
* 저장된 브라우저 화면은 기준 결과 전용입니다. 새 측정은 선택한 출력 디렉터리에 별도 기록되며 시간과 실패 수를 기준 결과와 비교할 수 있습니다. 그래프 생성, 재계산, 측정에는 실제 금융 계좌나 업무 문서가 필요하지 않습니다.
