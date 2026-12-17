# Luce

[English](README.md) · **한국어**

**Luce로 업무 규칙을 학습하고 선택지별 확률을 예측하는 소형 모델을 만들 수 있습니다.**

> 한 번만 주문했는데 두 번 결제됐어요. 오늘 안에 처리해 주세요.

이런 문의가 들어오면 Luce에 한 번만 요청해도 세 가지 질문에 대한 답을 받습니다.

| 유형 | 질문 | 모델이 반환하는 값 |
| --- | --- | --- |
| `choice` | 어느 팀이 처리해야 할까? | 결제·배송·기술 지원·기타 중 가장 유력한 항목과 각 항목의 확률 |
| `score` | 얼마나 급한 문의일까? | 낮음부터 긴급까지 각 단계의 확률과 점수의 기댓값 |
| `noul` | 고객이 화가 난 상태인가? | 고객이 화가 났을 확률 |

업무를 한 문장으로 설명하면 `luce init`이 질문과 선택지의 초안을 만듭니다. 직접 준비한 데이터에 라벨을 붙이거나 LLM으로 데이터를 생성한 뒤, 공개 언어 모델에 LoRA와 결정 헤드(decision head)를 붙여 학습합니다. 추론할 때는 텍스트를 생성하지 않고 선택지별 확률을 계산합니다.

**확률 보정**이 잘된 모델이라면 확률을 90%로 예측한 답 100개 중 약 90개가 맞습니다. Luce는 실제 정답이 있는 데이터로 이 관계를 측정하고, 확률이 낮은 답은 사람이 검토할 수 있도록 따로 모읍니다.

[브라우저 데모](https://huggingface.co/spaces/noscienthoon/luce-live-triage) · [빠른 시작](#빠른-시작) · [데이터 형식](#데이터-형식) · [실험 결과](#실험-결과) · [하드웨어](#하드웨어)

## 데모

[브라우저에서 고객 문의 분류 데모 열기](https://huggingface.co/spaces/noscienthoon/luce-live-triage)

RTX 4070 SUPER 한 장에서 Qwen3-4B-Base와 LoRA로 실행한 결과를 재생합니다. GPU 없이도 문의별 담당 팀, 우선순위, 고객 감정의 예측 확률과 처리 시간, 누적 GPU 비용을 볼 수 있습니다.

![고객 문의가 도착하면 세 질문의 예측 확률이 표시되고 불확실한 답은 검토 목록으로 이동합니다.](media/live_triage.gif)

직접 `luce serve`를 실행하면 `/demo`에서 새 문의를 입력할 수 있습니다. 입력을 바꿀 때마다 `/v1/ask`를 호출하고, 각 질문에서 가장 높은 확률이 0.9 미만이면 그 질문을 검토 목록에 넣습니다.

<details>
<summary>데모 재생 방법과 학습·서버 실행 녹화 보기</summary>

[`scripts/make_replay.py`](scripts/make_replay.py)가 서버 응답과 지연 시간을 [`luce/demo_replay.json`](luce/demo_replay.json)에 저장합니다. 서버에서 `/demo?replay=1`을 열거나 정적 웹 서버에서 `luce/demo.html?replay=1`을 열면 기록된 결과를 재생합니다. 위 화면은 [`scripts/record_demo.py`](scripts/record_demo.py)와 Playwright로 녹화했습니다.

![터미널에서 고객 문의 분류 서버를 실행하는 과정](media/serve_demo.gif)

![학습 전 평가부터 2에포크 학습과 확률 보정까지의 과정](media/rule_tickets_train.gif)

</details>

## 빠른 시작

Python 3.10 이상과 Git이 필요합니다. 새 가상 환경에서 설치하세요.

```bash
python -m pip install "git+https://github.com/scienthoon/luce"
```

### 1. 질문과 선택지 만들기

아래 예시는 Vercel AI Gateway를 사용합니다. 먼저 `AI_GATEWAY_API_KEY` 환경 변수를 설정하세요. `--teacher`로 지정한 모델은 질문을 설계하고 정답을 붙이는 **교사 모델**입니다. 이 명령은 교사 모델을 호출하므로 서비스에 따라 비용이 발생합니다.

```bash
luce init "한국어 고객 문의를 담당 팀에 배정하고 우선순위를 매긴 뒤 고객이 화가 났는지 판단한다" \
    --name route_support_tickets \
    --teacher "https://ai-gateway.vercel.sh/v1|openai/gpt-4o-mini"
```

생성된 `luce.yaml`에서 질문과 선택지를 확인하세요. 아래 예시를 그대로 실행하려면 질문 이름을 `queue`, `priority`, `angry`로 맞춰 주세요. `--name`으로 지정한 이름은 체크포인트 저장 경로에 쓰입니다.

- **기존 예시가 있다면** `luce init`에 `--examples examples.jsonl`을 추가하세요. 서로 다른 입력이 20개 이상이면 생성용 예시와 평가용 데이터를 자동으로 나눕니다.
- **API 호출 없이 시작하려면** 새 디렉터리에서 `--teacher`를 빼고 실행하세요. 설정 파일의 `TODO`를 직접 채운 뒤 데이터 생성 단계에서 교사 모델을 지정할 수 있습니다.

<details>
<summary>교사 모델 바꾸기</summary>

기본 교사 모델은 없습니다. OpenAI 호환 API를 `--teacher "URL|MODEL"`로 지정하거나 `luce.yaml`의 `synth.teacher`에 저장하세요.

```text
--teacher "https://ai-gateway.vercel.sh/v1|anthropic/claude-sonnet-5"
--teacher "https://api.openai.com/v1|gpt-5"
--teacher "http://localhost:11434/v1|qwen2.5:7b"
```

API 키는 `LUCE_TEACHER_API_KEY`, `OPENAI_API_KEY`, `AI_GATEWAY_API_KEY` 순으로 찾습니다. 마지막 예시는 로컬 Ollama에서 실행 중인 모델을 사용하며 키가 필요 없습니다.

`luce synth`에 `--writer`를 지정하면 입력 생성과 라벨링에 서로 다른 모델을 쓸 수 있습니다. 예를 들어 로컬 모델로 고객 문의를 만들고 교사 모델로 정답을 붙일 수 있습니다.

</details>

### 2. 데이터 생성과 학습

```bash
# API를 호출하거나 파일을 쓰지 않고 예상 호출 수와 토큰 수를 확인합니다.
luce synth --n 500 --dry-run

# 입력 500개를 생성하고 각 입력에 대해 선택한 질문들의 정답을 구합니다.
luce synth --n 500

# 기본 백본은 Qwen3-4B-Base입니다.
luce train --grad-checkpointing
```

`--n 500`은 입력 500개를 뜻합니다. 입력마다 질문 3개에 답하면 총 1,500행이 됩니다. 교사 모델의 투표 횟수와 재시도에 따라 API 호출 수는 달라집니다. 결과는 `data/synth/` 아래의 `train.jsonl`, `val.jsonl`, `synth_report.json`에서 확인할 수 있습니다.

### 3. 실제 데이터로 확률 보정하기

업무를 대표하는 실제 입력에 정답을 붙여 [JSONL 형식](#데이터-형식)의 `real.jsonl`을 준비합니다. 처음에는 100~300건을 권장합니다. `luce init`에서 자동으로 나눈 파일이 있다면 그 파일을 쓸 수 있습니다.

```bash
# 질문 유형별로 온도(T)를 맞추고 체크포인트에 저장합니다.
luce eval --checkpoint checkpoints/route_support_tickets \
    --real real.jsonl --fit-temperature --save

# 최종 성능은 학습·보정에 쓰지 않은 별도 테스트 파일에서 측정합니다.
luce eval --checkpoint checkpoints/route_support_tickets --real test.jsonl
```

`--fit-temperature`는 모델이 출력한 확률과 실제 정답률이 가까워지도록 온도 값을 조정합니다. `--save`를 함께 쓰면 서버도 그 값을 사용합니다. 학습 중 체크포인트를 고를 때 실제 데이터를 쓰려면 `luce train --real real.jsonl`을 실행하세요.

실제 라벨이 아직 없다면 `luce eval --checkpoint checkpoints/route_support_tickets --synth data/synth/val.jsonl`로 동작을 점검할 수 있습니다. 이때 출력되는 `[in-synth]` 수치는 합성 데이터에서 측정한 결과입니다.

### 4. API로 질문하기

```bash
luce serve --checkpoint checkpoints/route_support_tickets \
    --host 127.0.0.1 --port 8000 --review review.jsonl
```

서버가 시작되면 브라우저에서 `http://127.0.0.1:8000/demo`를 열거나 다른 터미널에서 요청을 보냅니다. 질문 문구와 선택지는 학습할 때 사용한 `luce.yaml`에 맞춰 주세요.

```bash
curl -s http://127.0.0.1:8000/v1/ask -H 'Content-Type: application/json' -d '{
  "state": {
    "channel": "email",
    "customer_tier": "gold",
    "subject": "중복 결제",
    "body": "한 번만 주문했는데 두 번 결제됐어요. 오늘 안에 처리해 주세요."
  },
  "questions": {
    "queue": {
      "type": "choice",
      "prompt": "어느 팀이 처리해야 하나요?",
      "options": {
        "billing": "결제, 환불, 중복 청구",
        "shipping": "배송",
        "technical": "기술 지원",
        "general": "기타 문의"
      }
    },
    "priority": {
      "type": "score",
      "prompt": "처리 우선순위는 어느 정도인가요?",
      "levels": ["낮음", "보통", "높음", "긴급"]
    },
    "angry": {"type": "noul", "prompt": "고객이 화가 난 상태다."}
  }
}'
```

응답의 `answers.queue.choice`는 담당 팀, `answers.priority.score`는 0~3 사이의 기댓값, `answers.angry.noul`은 고객이 화가 났을 확률입니다. `review`에는 질문별 검토 여부가 표시됩니다. `review.jsonl`에 쌓인 항목은 사람이 `label`을 채운 뒤 `luce train --append review.jsonl`로 학습에 추가할 수 있습니다.

## 데이터 형식

학습과 평가에는 한 줄에 JSON 객체 하나를 쓰는 JSONL 파일을 사용합니다. **한 줄은 입력 하나에 대한 질문 하나**입니다. 같은 문의에 질문이 세 개라면 같은 `state`를 세 줄에 반복합니다. API 요청의 `prompt`에 해당하는 필드 이름은 여기서 `question`입니다.

```jsonl
{"state":"한 번만 주문했는데 두 번 결제됐어요.","type":"choice","question":"어느 팀이 처리해야 하나요?","options":{"billing":"결제와 환불","shipping":"배송"},"label":"billing"}
{"state":"한 번만 주문했는데 두 번 결제됐어요.","type":"score","question":"처리 우선순위는 어느 정도인가요?","levels":["낮음","보통","높음"],"label":2}
{"state":"한 번만 주문했는데 두 번 결제됐어요.","type":"noul","question":"고객이 화가 난 상태다.","label":false}
```

`state`에는 문자열이나 JSON 객체를 넣습니다. 정답이 하나면 `label`을 사용하고, 교사 모델의 투표 비율처럼 확률 분포를 학습시키려면 `label_probs`를 사용합니다.

| 유형 | `label` | `label_probs` 예시 |
| --- | --- | --- |
| `choice` | `options`의 키 | `{"billing": 0.9, "shipping": 0.1}` |
| `score` | 0부터 시작하는 단계 번호 | `[0.1, 0.2, 0.7]` |
| `noul` | `true` 또는 `false` | `0.8` (참일 확률) |

`luce init --examples`는 서로 다른 `state`가 20개 이상이면 입력을 두 그룹으로 나눠 `seeds.jsonl`과 `real.jsonl`에 저장합니다. 같은 입력에 딸린 질문은 항상 한 그룹에 들어갑니다. 20개 미만이면 `seeds.jsonl`만 만듭니다. 입력을 생성할 때 예시는 문체와 길이를 참고하는 데 쓰며, 생성 결과가 다른 결과나 예시와 겹쳐도 그대로 남습니다.

### 데이터 생성과 라벨링

```bash
# 질문마다 필요한 레코드 수를 다르게 지정합니다.
luce synth --questions queue,angry --counts queue=500,angry=200
luce synth --types noul --n 500

# 기존 입력 중 담당 팀 라벨이 없는 항목에만 라벨을 붙입니다.
luce synth --mode label --input events.jsonl --questions queue --out data/labeled

# 업무 규칙이 바뀌었다면 해당 질문의 라벨만 교체합니다.
luce synth --mode relabel --input labeled.jsonl --questions queue --out data/revised

# 기존 학습·검증 세트에 새로 생성한 입력이나 파일에서 읽은 입력을 추가합니다.
luce synth --mode append --n 100 --out data/tickets
luce synth --mode append --input new_events.jsonl --out data/tickets
```

기본 설정에서는 입력을 생성하는 모델에 정답 비율을 지정하지 않습니다. 교사 모델이 실제로 붙인 라벨에 따라 분포가 정해집니다.

- `synth.grid`에서 언어, 길이, 말투 같은 입력 특성의 비율을 조절합니다. 예를 들어 `luce synth --grid-ratios '{"language":{"ko":70,"en":30}}' --dry-run`으로 한국어와 영어의 비율을 설정해 계획을 확인할 수 있습니다.
- `synth.answer_ratios`로 학습 데이터의 정답 비율을 요청할 수 있습니다. 입력마다 선택지가 달라지는 질문에는 `dynamic_options: true`를 사용합니다.
- `append`는 기존 행과 학습·검증 구분을 유지합니다. 중복 행도 추가하므로 같은 입력으로 다시 실행하면 결과가 한 번 더 쌓입니다.

모든 모드에서 `--dry-run`을 지원합니다. 입력 형식, 개수 계산 방식, 라벨 분포 설정은 [데이터 생성과 라벨링 가이드](docs/SYNTH.md)에 정리돼 있습니다.

### 한국어 공개 데이터셋 사용하기

직접 데이터를 생성하지 않고 공개 데이터셋으로 학습해 볼 수도 있습니다. 앞서 만든 고객 문의 설정이 적용되지 않도록 새 디렉터리에서 실행하세요.

```bash
python -m pip install "luce[hf] @ git+https://github.com/scienthoon/luce"

# KLUE 뉴스 제목 주제 분류와 네이버 영화 리뷰 감성 분류
luce convert hf --preset klue_ynat --preset nsmc --out data/ko
luce train --data data/ko/train.jsonl --val data/ko/val.jsonl --out checkpoints/ko
```

`arc_easy`, `boolq`, `banking77`, `openbookqa`, `commonsense_qa`, `hellaswag` 프리셋도 지원합니다.

## 실험 결과

고객 지원 규칙을 한 문단으로 설명하고 LLM으로 문의 1,000건에 대한 학습 데이터 3,000행을 만들었습니다. RTX 4070 SUPER 한 장에서 Qwen3-4B-Base를 2에포크 학습한 뒤, 규칙으로 정답을 생성한 별도 문의 988건에 세 질문씩 물었습니다. 총 2,964개 답의 **정확도는 91.1%, 기대 보정 오차(ECE)는 0.022**였습니다. 담당 팀 분류는 100.0%, 고객 감정 판단은 98.6%, 우선순위 예측은 74.6%였습니다.

아래 표의 정확도 단위는 %입니다. ECE는 각 예측의 최고 확률을 기준으로 15개 구간을 나눠, 구간별 평균 확률과 실제 정답률의 차이를 가중 평균한 값입니다. 0에 가까울수록 두 값이 잘 맞습니다. 실험 조건과 정정 내역은 [실험 일지](EXPERIMENTS.md)에 있습니다.

### 업무 규칙을 학습하면 얼마나 달라질까?

고객 문의 300건에 질문을 세 개씩 붙인 검증 세트에서 비교했습니다. 우선순위는 문의 유형별 기본 긴급도에 고객이 화가 났으면 1점, 고객 등급이 골드 또는 엔터프라이즈면 1점을 더해 정합니다. 문의 본문에는 이 계산 규칙이 없으며 라벨의 5%에는 무작위로 오류를 넣었습니다.

| 지표 | Qwen2.5-3B 프롬프팅 | Luce 3B | Jev 제로샷 |
| --- | ---: | ---: | ---: |
| 담당 팀 (`choice`, 4개) | 93.0 | **95.3** | 89.0 |
| 고객이 화가 났는지 여부 (`noul`) | 64.3 | **95.0** | 91.7 |
| 우선순위 (`score`, 4단계) | 34.3 | **97.3** | 44.7 |
| 전체 900개 답의 ECE | 0.105 | **0.003** | 0.107 |
| 다시 맞춘 온도(T) | 0.85 | 1.21 | 2.74 |

Luce는 같은 생성기로 만든 학습 데이터 8,100행을 사용했습니다. 같은 3B 백본에서 우선순위 정확도가 34.3%에서 97.3%로 올랐습니다. ECE 0.003은 이 표본 크기에서 보정 오차를 구별하기 어려운 수준입니다. Jev는 TypeSafe가 제공하는 모델로, 이 과제에 맞춘 추가 학습 없이 Vercel AI Gateway에서 실행했습니다. [실험 일지](EXPERIMENTS.md)의 E2·E3·E13과 [Jev 원본 응답](https://github.com/scienthoon/jev-ood-calibration)을 참고하세요.

### 학습에 쓰지 않은 공개 벤치마크

ARC-Easy와 BoolQ만 학습한 Luce를 세 가지 새 데이터셋에서 평가했습니다. Luce의 온도는 학습 과정에서 정한 값을 그대로 썼습니다.

| 평가 데이터 | 프롬프팅 3B | Luce `isolated` 3B | Luce `label` 3B | 프롬프팅 7B | Jev |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenBookQA (500) | 76.2 | 68.4 | **79.8** | 83.2 | 94.2 |
| CommonsenseQA (1,221) | 77.7 | 76.2 | **78.8** | 81.2 | 88.1 |
| HellaSwag (2,000) | 65.8 | 65.5 | 63.6 | 77.0 | 86.1 |

`label` 모드는 세 과제 중 두 과제에서 같은 크기의 프롬프팅 기준선을 넘었습니다. 반면 **새 과제에서는 예측 확률이 실제 정답률보다 높았습니다.** 진단을 위해 온도를 다시 맞추자 2.5~3.3이 나왔습니다. 새로운 업무에 적용할 때는 실제 라벨로 확률을 다시 보정한 뒤 자동 처리 기준을 정하세요.

프롬프팅 모델을 3B에서 7B로 키우면 정확도가 3~11%p 올랐습니다. 학습에 포함된 BoolQ에서는 같은 3B 백본에 결정 헤드를 학습해 약 8%p 개선했습니다. Jev의 모델 크기와 학습 데이터가 공개 벤치마크와 얼마나 겹치는지는 확인할 수 없어 수치를 참고용으로 실었습니다. openjev는 같은 평가 코드로 측정하지 않아 표에서 제외했습니다.

### 피싱 메일, 고객 문의, GitHub 이슈, 미로 실험

E17에서는 Qwen3-4B-Base를 과제별로 2~3에포크 학습했습니다. 별도 보정 세트에서 온도를 맞추고 테스트 세트에서 평가했습니다. 아래에는 미로의 질문을 바꾼 후속 실험 E19도 포함했습니다.

**다수 답**은 각 질문에서 가장 흔한 정답만 계속 골랐을 때의 정확도입니다. **†**가 붙은 Jev 수치는 Luce와 평가 항목이 달라서 참고용으로만 볼 수 있습니다.

| 과제 (평가 항목 수) | 학습 라벨 수 | Luce | 다수 답 | Jev 제로샷 | ECE (Luce / Jev) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 피싱 메일 판별 (500) | 1,000 | **97.4** | 50.0 | 62.6† | 0.010 / 0.154† |
| 문의 담당 팀 4개 중 선택 (988) | 3,000 | **100.0** | 26.6 | — | — |
| 문의 우선순위 4단계 (988) | 3,000 | **74.6** | 36.8 | — | — |
| 고객의 분노 여부 (988) | 3,000 | **98.6** | 71.8 | — | — |
| 문의 세 질문 합계 (2,964) | 3,000 | **91.1** | 45.1 | 75.1† | 0.022 / 0.107† |
| GitHub 이슈 유형 4개 중 선택 (평가 세트 전체 500건) | 500 | 86.9 | 62.8 | 84.7 | 0.044 / 0.100 |
| GitHub 이슈 우선순위 4단계 (73) | 962 | 41.1 | 30.1 | 37.5 | — |
| 미로 위험도 4단계 (880) | 1,500 | 85.3 | **85.3** | 65.6 | 0.041 / 0.221 |
| 미로에서 세 수 안에 사망할지 여부 (880) | 1,500 | 86.1 | **86.1** | — | — |
| 미로에서 가장 안전한 방향 선택 (880) | 1,500 | 29.2 | **44.2** | 41.4 | — |
| 방향별 생존 확률과 회전 증강 적용 (880, 동점 인정) | 10,512 | **68.1** | 44.2 | 55.3 | — |

- **피싱 메일**의 Jev 수치는 벤치마크 작성자가 PhishNChips v5.2 전체 2,000건에서 측정했습니다. Luce는 그중 테스트용 500건을 평가했습니다.
- **고객 문의**의 Jev 수치는 같은 생성기로 만든 E13의 검증 데이터 900행에서 가져왔습니다. Luce의 테스트 데이터는 2,964행입니다.
- **GitHub 이슈와 미로**는 같은 테스트 입력으로 Jev를 직접 실행했습니다. 데이터 수집 코드는 [`scripts/`](scripts/)에, 비교 조건은 [실험 일지](EXPERIMENTS.md)의 E17-D에 있습니다.

#### 미로에서 85.3%가 나온 이유

초기 모델은 미로 880개를 모두 같은 위험도로 분류했습니다. 사망 여부도 매번 같은 답을 냈습니다. 두 질문 모두 다수 답과 정확도가 같았습니다. 정답 확률 분포까지 비교하면 학습 데이터의 클래스 비율을 그대로 반환하는 방법보다 오차가 컸습니다(NLL 0.668 대 0.539, Brier 0.281 대 0.264). 가장 안전한 방향을 고르는 정확도도 다수 답보다 15%p 낮았습니다. 공개 생성기로 정답을 재구성해 이 문제를 짚어 주신 [TianyuCodings](https://github.com/TianyuCodings/NanoJev/issues/9) 덕분에 기존 해석을 정정했습니다.

후속 실험에서는 방향마다 “첫 수에 이쪽으로 가면 세 수 동안 살아남을 확률은 얼마인가?”를 물었습니다. 이 값을 `Q3(s,a)`로 두고 방향별로 독립적으로 학습한 뒤, 확률이 가장 높은 방향을 골랐습니다. 지도를 회전할 때 방향 이름도 함께 바꿔 학습 데이터를 늘렸습니다.

**생존 확률 손실**은 최선의 수와 모델이 고른 수의 실제 생존 확률 차이입니다. 값이 작을수록 좋습니다. 여러 방향의 생존 확률이 공동 1위이면 어느 쪽을 골라도 정답으로 인정합니다.

| 방향 선택 방식 | 생존 확률 손실 | 동점을 인정한 정확도(%) |
| --- | ---: | ---: |
| 방향별 확률 학습 + 회전 증강 | **0.058** | **68.1** |
| 방향별 확률 학습만 적용 | 0.169 | 43.4 |
| 처음 학습한 `choice` 모델 | — | 44.7 |
| Jev 제로샷 | — | 55.3 |
| 항상 북쪽 선택 | 0.177 | 44.2 |
| 정답을 알고 최선의 수 선택 | 0 | 100 |

처음 모델의 29.2%와 44.7%는 동점 처리 방식에 따른 차이입니다. 학습 때보다 약 6배 큰 50×50 지도에서도 회전 증강을 적용한 모델의 생존 확률 손실은 0.044, 동점을 인정한 정확도는 70.5%였습니다. 매번 같은 방향을 고르는 최선의 방법은 각각 0.177, 42.0%였습니다. 방향별 확률에서 계산한 사망 확률(`1 − mean_a Q3`)의 테스트 평균 절대 오차는 0.045로, 고정값을 사용했을 때의 0.155보다 작았습니다.

[데이터 생성 코드](scripts/make_maze_q3.py) · [평가 코드](scripts/eval_maze_q3.py) · [실험 일지 E17-C·E19](EXPERIMENTS.md)

#### GitHub 이슈에서 자동화할 수 있는 범위

Kubernetes 이슈의 유형은 프롬프팅만으로도 약 83%를 맞혔습니다. 우선순위는 본문에 없는 운영 정책의 영향을 받았습니다. 다수 답과 프롬프팅은 각각 30.1%, 우선순위만 학습하면 34.2%, Jev는 37.5%, 유형과 우선순위를 함께 학습하면 41.1%였습니다.

우선순위 평가 항목은 73개뿐이라 오차 범위가 약 ±11%p입니다. 최고 확률이 0.8에 이른 답은 하나도 없었고 0.6 이상인 답도 10%뿐이었습니다. 이 조건에서 자동 처리 기준을 0.8로 정하면 모든 우선순위 판단을 사람이 검토하게 됩니다.

## 작동 원리

| 명령 | 처리 과정 |
| --- | --- |
| `luce init` | 과제 설명과 예시에서 질문, 선택지, 입력 특성을 정해 `luce.yaml`에 저장합니다. |
| `luce synth` | 작성 모델이 입력을 생성하거나 기존 파일을 읽습니다. 교사 모델의 투표로 라벨을 정하고 입력 단위로 학습·검증 데이터를 나눕니다. |
| `luce train` | Qwen 백본에 LoRA(기본 랭크 16)와 결정 헤드를 붙입니다. 소프트 라벨에 대한 교차 엔트로피와 Brier 점수를 함께 최소화하며, 기본적으로 보정 후 음의 로그 우도(NLL)가 가장 낮은 체크포인트를 고릅니다. |
| `luce eval` | 정확도, NLL, Brier 점수, ECE를 계산합니다. 질문 유형별·출처별 성능과 확률 기준에 따른 자동 처리 비율 및 오답률을 확인할 수 있습니다. |
| `luce serve` | `POST /v1/ask` 요청에 답하고 최고 확률이 기준보다 낮은 질문을 검토 파일에 기록합니다. |

`model.mode: auto`는 학습 데이터와 선택지 구성을 보고 채점 방식을 선택한 뒤 이유를 출력합니다.

- **`bi`** — 질문별 선택지가 고정돼 있으면 선택지를 한 번 인코딩해 재사용합니다. E1에서 캐시를 채운 뒤 세 질문을 처리하는 데 약 40ms가 걸렸습니다.
- **`isolated`** — 입력마다 선택지가 바뀌면 질문과 각 선택지를 한 쌍으로 묶어 점수를 계산합니다. 언어 모델이 해당 선택지에 부여한 로그 확률도 반영합니다.
- **`label`** — 학습 레코드가 없고 모든 질문의 선택지가 26개 이하면 A~Z를 붙인 선택지의 확률을 읽습니다. 학습 전에는 프롬프팅 기준선에서 출발합니다. 선택지가 26개를 넘는 질문이 있으면 `isolated`를 선택합니다.

자세한 설계와 실험 과정은 [아키텍처 문서](docs/ARCHITECTURE.md)와 [실험 일지](EXPERIMENTS.md)에 있습니다.

## 백본 선택

기본값인 `model.backbone: auto`는 **Qwen3-4B-Base**를 선택합니다. E15에서 합성 문의를 사용해 라벨 수에 따른 검증 정확도(%)를 비교했습니다.

| 학습 라벨 수 | Qwen3 0.6B | Qwen3 1.7B | Qwen3 4B |
| --- | ---: | ---: | ---: |
| 250 | 67.9 | 71.9 | **77.7** |
| 1,000 | 82.1 | 84.3 | **88.8** |

메모리와 학습 시간을 줄이려면 `luce.yaml`의 `model.backbone`을 `Qwen/Qwen3-1.7B-Base` 또는 `Qwen/Qwen3-0.6B-Base`로 지정하세요. 라벨 1,000개 조건에서 1.7B의 학습 시간은 4B의 약 4분의 1이었고, 정확도는 1.7B가 약 4%p, 0.6B가 약 7%p 낮았습니다.

별도 모델 코드가 필요한 백본은 코드를 검토한 뒤 `model.trust_remote_code: true`와 `model.backbone_overrides`로 설정합니다. 예를 들어 ByteDance/Ouro-2.6B 실험에서는 `total_ut_steps: 4`를 사용했습니다.

## 하드웨어

Qwen3-4B-Base에 LoRA와 그래디언트 체크포인팅(`--grad-checkpointing`)을 적용하면 **VRAM 12GB인 GPU 한 장**에서 학습할 수 있습니다. 아래는 E17의 RTX 4070 SUPER 측정값입니다.

| 항목 | 측정값 |
| --- | --- |
| 입력 768토큰, 배치 크기 1 | 최대 10.7GB |
| 입력 512토큰, 배치 크기 2~4 | 약 9GB |
| 모델 로딩 | 약 8초 |
| 문의 한 건의 질문 세 개 처리 | 0.25~0.30초 |

과제별 학습 시간은 약 20분에서 한 시간 남짓이었고, RTX 4090에서는 같은 작업을 2~3배 빠르게 처리했습니다. 초기 실험(E0~E13)의 Qwen2.5-3B 교차 인코더 모드에는 16GB GPU를 사용했습니다.

호출당 지연 시간은 Luce가 RTX 4070 SUPER에서 약 0.25초, Jev가 TypeSafe 서버에서 약 0.11초였습니다. Jev는 별도 학습 없이 호출할 수 있습니다. Luce에서는 업무 규칙이 라벨에 반영돼 있을 때 학습 효과가 컸습니다.

## 적용 전 확인 사항

- **교사 모델의 이용 약관**을 확인하세요. 생성한 학습 데이터의 내부 사용과 그 데이터로 학습한 가중치의 공개에 서로 다른 조건이 적용될 수 있습니다.
- **확률 보정은 과제마다 다시 확인하세요.** 입력 분포나 업무 규칙이 바뀌면 실제 정답이 있는 데이터로 보정 상태를 점검하고 검토 기준을 정하세요.
- **합성 검증 데이터**는 실제 검증 데이터가 없을 때 체크포인트를 고르는 데 쓸 수 있습니다. `luce eval --synth`로 맞춘 온도는 체크포인트에 저장되지 않습니다.
- **`score`의 기본값은 `score_sigma: 0`입니다.** 정답 단계에만 확률을 부여합니다. 인접 단계에도 확률을 나누면 최빈 단계의 확률이 낮아져 전체 온도 보정에 영향을 줄 수 있습니다. 점수의 기댓값을 활용할 때 이 방식을 고려하세요.

## 관련 프로젝트와 자료

Luce는 [TypeSafe의 Jev](https://typesafe.ai)와 같은 세 가지 질문 유형을 사용합니다. [TechCrunch의 Jev 소개 기사](https://techcrunch.com/2026/09/18/a-new-kind-of-ai-model-from-a-chatgpt-inventor-is-thrilling-developers/)에서 다룬 합성 데이터 학습 방식을 각자의 업무에 적용할 수 있도록 데이터 생성부터 학습과 평가까지 전 과정을 공개했습니다. Jev와 System One은 TypeSafe가 사용하는 명칭입니다.

- Jev 관련 공개 구현으로는 [TheoLeeCJ/openjev](https://github.com/TheoLeeCJ/openjev), [AlexWortega/openjev](https://huggingface.co/AlexWortega/openjev), [mithalouni/system-one-open](https://github.com/mithalouni/system-one-open), [TianyuCodings/NanoJev](https://github.com/TianyuCodings/NanoJev), [Mapika/decider](https://github.com/Mapika/decider), [ikermoel/open-alternative-jev](https://github.com/ikermoel/open-alternative-jev)가 있습니다.
- 벤치마크에는 [jev-phishing-bench](https://github.com/anisselbd/jev-phishing-bench)의 PhishNChips, [NanoJev-Data](https://huggingface.co/datasets/C-Tianyu/NanoJev-Data)의 미로, [TypeSafe 공개 평가](https://evals.typesafe.ai)를 사용했습니다.
- [SamuelSacco/jev-exploration](https://github.com/SamuelSacco/jev-exploration)은 여러 연구자의 Jev 측정 결과를 모은 저장소입니다. 이 프로젝트의 측정 기록은 [jev-ood-calibration](https://github.com/scienthoon/jev-ood-calibration)에 있습니다.
- [argilla-io/synthetic-data-generator](https://github.com/argilla-io/synthetic-data-generator)와 [neulab/prompt2model](https://github.com/neulab/prompt2model)도 자연어로 과제를 설명하고 데이터를 생성해 모델을 학습합니다.

## 저장소 구조

| 경로 | 내용 |
| --- | --- |
| [`luce/`](luce/) | CLI와 설정(`cli.py`, `config.py`), 질문 설계(`scaffold.py`), 데이터 생성(`synth.py`, `synth_run.py`), 데이터 변환(`convert.py`) |
| [`luce/model.py`](luce/model.py), [`train.py`](luce/train.py), [`eval.py`](luce/eval.py) | 백본·LoRA·결정 헤드, 학습, 평가 |
| [`luce/decision.py`](luce/decision.py), [`server.py`](luce/server.py), [`core.py`](luce/core.py) | 추론 엔진, FastAPI 서버, 프롬프팅 기준선 |
| [`tests/`](tests/), [`scripts/`](scripts/) | PyTorch 없이 실행할 수 있는 단위 테스트, 데이터 수집 및 벤치마크 스크립트 |
| [`EXPERIMENTS.md`](EXPERIMENTS.md), [`LUCE_PLAN.md`](LUCE_PLAN.md), [`docs/`](docs/) | 실험별 데이터와 설정, v0.2 명세 및 진행 상황, 설계·데이터 생성 문서 |

학습 데이터, 체크포인트, 실행 로그는 저장소에 포함하지 않습니다. 데이터는 `luce convert` 또는 `luce synth`로 만들 수 있습니다. ARC와 BoolQ로 학습한 [Ouro-2.6B 체크포인트](https://huggingface.co/noscienthoon/ouro-2.6b-decision-lora)에는 독립 실행용 `inference.py`가 포함돼 있습니다.

## 기여하기

한국어와 영어로 이슈와 PR을 받습니다. 공개 벤치마크 결과를 공유할 때는 실행한 명령과 `luce eval`의 보정 결과, 확률 기준별 오답률 표를 함께 올려 주세요. 자세한 절차는 [기여 가이드](CONTRIBUTING.md)를 참고하세요.

## 라이선스

Luce 코드는 [Apache-2.0](LICENSE)으로 배포합니다. `luce-examples/`에 공개하는 체크포인트에는 학습 데이터의 라이선스가 적용됩니다. ARC와 KLUE는 CC BY-SA 4.0, BoolQ는 CC BY-SA 3.0, Banking77은 CC BY 4.0, NSMC와 합성 고객 문의는 CC0입니다.
