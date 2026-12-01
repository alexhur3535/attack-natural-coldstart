# KR-EASE 유도 메모 (수식만, 논문 문장 아님)

기호. X ∈ {0,1}^{m×n}, G = XᵀX, P ∈ ℝ^{n×n} (대각 0), λ, μ ≥ 0.

목적함수

    L(B) = ||X − XB||²_F + λ||B||²_F + μ||B − P||²_F,   s.t. diag(B) = 0

라그랑지안 (Γ = diag(γ_1, …, γ_n))

    L(B, Γ) = L(B) + 2 · tr(Γᵀ B)      (계수 2는 편의상)

정류 조건 (∂/∂B, 양변 1/2)

    −G + G B + λB + μ(B − P) + Γ = 0
    (G + (λ+μ) I) B = G + μP − Γ

Q = (G + (λ+μ) I)⁻¹, B̂ = Q (G + μP) 이라 두면

    B = B̂ − Q Γ

대각 제약 B_jj = 0

    B̂_jj − Q_jj γ_j = 0   ⇒   γ_j = B̂_jj / Q_jj

따라서

    B = B̂ − Q · diag(diag(B̂) ⊘ diag(Q))

특수한 경우

- μ = 0. B̂ = Q G = I − λQ, B̂_jj = 1 − λQ_jj. i ≠ j 에서
  B_ij = −λQ_ij − Q_ij (1 − λQ_jj)/Q_jj = −Q_ij / Q_jj (EASE).
  확인. `tests/test_core.py::test_krease_mu0_equals_ease` (최대 차이 < 1e-10).
- 콜드스타트 열 j (G의 j행과 j열이 0). B의 j열 = μ Q P_{:,j} − Q_{:,j} · (μ (Q P)_{jj} / Q_jj). 데이터 항이 없고 사전 정보에서만 온다.
  확인. `tests/test_core.py::test_krease_cold_column_from_prior`.
- 정류 조건 잔차. (G + (λ+μ)I)B − G − μP 의 비대각 성분이 0 (대각은 승수가 흡수).
  확인. `tests/test_core.py::test_krease_diag_zero_and_stationarity`.

순위 점수 (5.4절, krease_check.py와 같음)

    s(u, ·) = zscore_row(x_u B) − γ · log(f + 1),   f = 학습 행렬의 기법 빈도

계산량. n = 627 이므로 n×n 역행렬 한 번. 학습 시간은 1초 미만.

## EASE(λ+μ)와 사전 정보 보정항으로 쪼개기 (2026-11-20 추가)

C = Q P 라 두면 B̂ = Q G + μ C 이고, Q G 부분은 λ' = λ+μ 인 EASE의 B̂와 같다. 대각 보정이 선형이므로

    B_KR(λ, μ) = B_EASE(λ+μ) + μ · ( C − Q · diag(diag(C) ⊘ diag(Q)) )

i ≠ j 성분으로 쓰면 B_KR_ij = B_EASE_ij(λ+μ) + μ (C_ij − Q_ij C_jj / Q_jj).
확인. `tests/test_core.py::test_krease_equals_ease_lam_plus_mu_plus_prior_term` (비대각 최대 차이 < 1e-8).
뜻. 사전 정보의 효과는 (1) 릿지를 λ에서 λ+μ로 키우는 것과 (2) μ·C에서 오는 보정항으로 나뉜다.
(1)만의 효과는 EASE를 λ+μ로 둔 대조(matched ridge)로 따로 잴 수 있다.

## 가까운 선행 목적함수 (수식 비교, 2026-11-20 원문 확인)

| 방법 | 목적함수 | 해 | 사전 정보 강도 |
|---|---|---|---|
| EASE (Steck 2019) | ‖X − XB‖² + λ‖B‖², diag(B)=0 | 전역 n×n 역행렬 | 없음 |
| KR-EASE (이 논문) | ‖X − XB‖² + λ‖B‖² + μ‖B − P‖², diag(B)=0 | 전역 n×n 역행렬, 대각 승수 | 모든 기법에 같은 μ |
| TailSpec-EASE (Shen 2026, arXiv 2609.26143 v1 식 10, 11) | 기법 i마다 ‖x_i − X_{N_i} b_i‖² + λ‖b_i‖² + μ g_i ‖b_i − h_i^loc‖², i ∉ N_i | 지역 이웃 N_i (CF 이웃 ∪ KG 이웃) 위의 릿지 해 b_i = (X_{N_i}ᵀX_{N_i} + (λ+μg_i)I)⁻¹ (X_{N_i}ᵀx_i + μ g_i h_i^loc) | 인기도에 따라 줄어드는 g_i (γ=0이면 g_i ≡ 1) |

- 원문 대조로 확인한 사실. TailSpec-EASE에서 γ=0, N_i를 i를 뺀 전체 기법으로 두면 열 단위 목적함수는 KR-EASE의 열 i와 같은 꼴이다. 차이는 대각 0을 승수로 지키는 대신 i를 이웃에서 빼는 것 (이 경우 두 해는 같은 문제의 다른 표현), 사전 정보 h_i가 KG 관계의 스펙트럼 전파라는 것, g_i, 지역 이웃이다.
- TailSpec-EASE는 같은 KG 연산자를 점수 단계에서 섞는 기준선(Smooth, Diffuse, 검증 튜닝 혼합 가중치)과 비교했다 (표 4).
- Jeunen 외 (RecSys 2020)는 부가 정보를 닫힌 형태 선형 모델에 넣는 다른 방식(부가 정보 행렬을 함께 재구성)이다. 본문 비교는 원문을 따로 확인한 뒤에 쓴다 (서지만 확인됨).
