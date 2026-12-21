# S&P 500 주간 스크리닝 & Gemini 심층 리포트 자동화

S&P 500 전체 종목을 매주 전수조사하여 **[주봉 200이동평균선 하회 + ROE 20% 이상]** 조건을 만족하는 미국 주식을 발굴하고, **Google Gemini API (`gemini-2.5-flash`)**로 한국어 심층 리포트를 생성해 **Gmail HTML 이메일**로 자동 발송하는 Python + GitHub Actions 프로젝트입니다.

---

## 주요 기능

1. **S&P 500 2단계 정밀 전수조사 (`screener.py`)**
   - 위키피디아(`List of S&P 500 companies`)에서 최신 구성 종목을 크롤링 (`.` → `-` 자동 치환, 예: `BRK.B` → `BRK-B`).
   - **리츠(Real Estate) 섹터 제외:** 감가상각으로 PER·ROE 왜곡이 큰 리츠 섹터를 사전 제외.
   - **1단계 (속도 최적화):** `yf.download(..., period="5y", interval="1wk", auto_adjust=True, threads=True)`로 일괄 다운로드 후 `현재가 < 200주 단순이동평균선(200W SMA)` 종목만 1차 필터링.
   - **2단계 (재무 건전성):** 1차 통과 종목에 대해서만 `yf.Ticker(ticker).info`를 호출하여 **`ROE >= 20%` AND `0 <= 부채비율(D/E) <= 150%`** 조건을 충족하는 우량주만 선별(고부채·자본잠식 ROE 착시 제거).
   - **확장 지표 수집:** 배당수익률(이상치 교차검증), `Trailing PER`, `FCF`(잉여현금흐름 흑자/적자), 다음 실적발표일(`ticker.calendar` 기반) 추가 수집.
   - 200주선 대비 하락 괴리폭이 큰 순(예: `-67.2%` → `-18.0%` → `-3.1%`)으로 정렬하며, 개별 종목 오류 시 안전 스킵.

2. **과거 포착 종목 누적 기록, 신규 진입(NEW) 판별 및 월간 추적 (`tracker.py`, `data/history.csv`)**
   - 기존 `data/history.csv`의 `유지` 상태 종목과 비교해 이번 주 새로 포착된 종목에 `is_new = True` 플래그 부여.
   - **매월 첫째 주(KST 기준 1일~7일)** 실행 시 기존 `유지` 종목의 누적 수익률, 동일 기간 `SPY` 대비 초과수익률(Alpha), 현재 200주선 대비 위치 및 최신 ROE를 계산.
   - 자동 상태 업데이트: `퇴출`(ROE 15% 미만) / `졸업`(200주선 대비 +5% 이상 돌파 안착) / `유지`.
   - GitHub Actions 실행 종료 후 변경된 `data/history.csv`를 저장소에 자동 `commit & push`.

3. **Google Search 그라운딩 기반 두괄식 심층 리포트 (`reporter.py`)**
   - `google-genai` SDK + **Google Search 그라운딩(`tools=[{"google_search": {}}]`)**을 활성화하여 실제 최신 분기 실적·가이던스·소송·업황 뉴스를 반영한 하락 원인 분석.
   - 부채비율 100% 이하 & FCF 흑자이면서 낙폭이 크거나 신규 진입(`NEW`)한 핵심 우량주 최대 5개를 우선 선정해 심층 브리핑.
   - **결론 우선(두괄식) 구성:** ① 이번 주 요약 & 최우선 체크 포인트 → ② 이번 주 신규 진입(NEW) 종목 → ③ 핵심 종목 심층 브리핑(최대 5개) → ④ *(매월 첫째 주)* 월간 추적 리포트 → ⑤ 전체 조건 충족 종목 요약 표(부록).

4. **HTML 이메일 & PDF 인쇄 최적화 (`mailer.py`)**
   - Gmail SMTP SSL (`smtp.gmail.com:465`) 사용 (`RECEIVER_EMAIL` 쉼표 구분 복수 수신자 지원).
   - 조건부 하이라이트: **부채비율 100% 이하 & Forward PER 15배 이하** 핵심 저평가 우량주 행 연한 초록색(`#eef8f0`) 강조, **부채비율 120% 초과** 붉은색(`#c0392b`) 경고, 신규 진입 `[NEW]` 배지 표시.
   - 긴 기업명 1줄 말줄임(`max-width: 160px`), PDF 인쇄 시 표 행 잘림 방지(`page-break-inside: avoid`), 하단 푸터 단독 면책 조항 적용.

---

## 프로젝트 구조

```text
.
├── .github/
│   └── workflows/
│       └── weekly_report.yml   # 매주 토요일 09:00 KST 정기 실행 + 수동 실행 + CSV 자동 커밋
├── data/
│   └── history.csv             # 과거 포착 종목 누적 기록
├── main.py                     # 파이프라인 진입점 및 CLI 옵션 처리
├── screener.py                 # S&P 500 크롤링 및 2단계 스크리닝
├── tracker.py                  # history.csv 관리, 월간 SPY Alpha 계산 및 상태 갱신
├── reporter.py                 # Gemini API 리포트 생성 및 1줄 진단 파싱
├── mailer.py                   # Markdown -> HTML 변환 및 Gmail SMTP 발송
├── requirements.txt            # Python 패키지 목록
├── .env.example                # 환경변수 템플릿
├── .gitignore
└── README.md
```

---

## 로컬 설치 및 테스트 방법

### 1. Python 가상환경 생성 및 패키지 설치 (Python 3.11+)

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 환경변수 파일(`.env`) 설정

`.env.example`을 복사하여 `.env` 파일을 만들고 실제 키 값을 입력합니다.

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=발급받은_Gemini_API_키
GMAIL_USER=발신용_지메일@gmail.com
GMAIL_APP_PASSWORD=구글_앱_비밀번호_16자리
RECEIVER_EMAIL=수신할_이메일@example.com
```

### 3. 로컬 테스트 실행 명령어

- **드라이런 (메일 발송·CSV 저장 없이 전체 파이프라인 확인 + 로컬 미리보기 저장):**
  ```bash
  python main.py --dry-run --output preview_report.md --output-html preview_report.html
  ```
- **빠른 스모크 테스트 (상위 30개 종목만 대상으로 테스트):**
  ```bash
  python main.py --dry-run --limit 30 --output preview_report.md
  ```
- **월간 추적 리포트 강제 테스트 (1일~7일이 아니어도 5번 섹션 포함):**
  ```bash
  python main.py --dry-run --force-monthly --output preview_report.md
  ```
- **실제 실행 (CSV 저장 + Gmail 발송):**
  ```bash
  python main.py
  ```

---

## GitHub Actions & Secrets 설정 가이드

### 1. Gmail 앱 비밀번호 발급
1. Google 계정 관리 → **보안** → **2단계 인증** 활성화.
2. Google 계정 검색창에서 **앱 비밀번호** 검색 → 앱 이름(예: `SP500 Screener`) 입력 후 16자리 비밀번호 생성.

### 2. Gemini API 키 발급
- [Google AI Studio](https://aistudio.google.com/apikey)에서 API Key를 생성합니다.

### 3. GitHub Repository Secrets 등록
GitHub 저장소 → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**에서 아래 4개 값을 등록합니다.

| Secret 이름 | 설명 |
| :--- | :--- |
| `GEMINI_API_KEY` | Google AI Studio에서 발급한 Gemini API 키 |
| `GMAIL_USER` | 발신자 Gmail 주소 (예: `myaccount@gmail.com`) |
| `GMAIL_APP_PASSWORD` | Google 2단계 인증 기반 16자리 앱 비밀번호 |
| `RECEIVER_EMAIL` | 리포트를 받을 이메일 주소 (쉼표로 여러 명 지정 가능) |

### 4. GitHub Actions 쓰기 권한 확인
- 워크플로우 파일에 `permissions: contents: write`가 이미 설정되어 있습니다.
- 만약 저장소 기본 정책에서 차단되어 있다면 **Settings → Actions → General → Workflow permissions**에서 **Read and write permissions**를 허용하세요.

### 5. 정기 실행 및 수동 실행
- **정기 실행:** 매주 토요일 오전 9시 (KST, `cron: "0 0 * * 6"`) 자동 실행.
- **수동 실행:** GitHub 저장소의 **Actions** 탭 → **S&P 500 Weekly Screener & Report** → **Run workflow** 버튼 클릭 (`force_monthly`, `dry_run` 옵션 선택 가능).
