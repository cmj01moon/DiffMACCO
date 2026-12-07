# DiffComp 식 (1)–(20)과 코드 대응

DiffComp 논문(CVPR 2026) 본문 Sec. 3.1–3.5의 식 (1)–(20)과 supplementary Table 1을 기준으로 구현한 내용을 정리한 문서입니다. 논문에 명시되지 않은 부분은 아래 "고정한 선택"에 따로 적었으며, 두 backbone 조건(OpenAI CLIP / MACCO)에 동일하게 적용됩니다. MACCO는 backbone 초기 가중치로만 쓰이고, MACCO 사전학습 loss는 DiffComp 학습에 추가하지 않습니다.

## 기호 대응

| 논문 기호 | 코드 이름 | 의미 |
|---|---|---|
| S (CSS 크기) | css.size | 인접 S x S patch 묶음 |
| S_ij (유사도) | similarity | phrase-superpatch cosine |
| omega_i | salience | phrase 중요도 |
| gamma, b | PSM.scale, PSM.bias | 학습 가능한 확률 변환 |
| alpha_base | dac.rho_base | global/text 보간 기본값 0.8 |
| alpha_j | weights | local text 보간 계수 |
| lambda (식 16) | dac.phi | local/global 합성 계수 0.4 |
| rho (식 20) | psm.rho | 제거 비율 목표 0.7 |
| tau | temperature / tau | Gumbel 및 alignment 온도 |

rho_base와 rho는 이름이 비슷하지만 서로 다른 변수다. 원문 렌더링의 식 (16)은 lambda이며,
코드의 phi는 내부 변수명일 뿐 연산 변경이 아니다.

## 식 (1)-(20) 전체 대조

분류:
- **일치**: 명시된 연산/구조를 그대로 구현했다. 실수 수식과 부동소수점의 비트 단위 일치를 뜻하지 않는다.
- **수학적으로 동치**: 정상 정의역에서 같은 값을 주는 표현으로 계산했다.
- **추가 가정**: 논문에서 결정되지 않는 범위, 경계 처리, 배치 축약 또는 미분 방식을 정했다.
하나의 식에 기본 연산과 예외/학습 규칙이 함께 있을 때 분류를 병기한다.

| 식 | 논문 연산 | 실제 코드 대응 | 분류 및 확인 결과 |
|---|---|---|---|
| (1) | 인접 S x S patch를 겹치지 않게 묶음, Ns=L/S² | models/css.py: spatial_groups | **일치**. 16x16 grid, S=4 -> 16개 그룹 x 16개 patch. 독립 공간 좌표 oracle과 기존 전체 coverage 검사. |
| (2) | 각 그룹의 원래 위치 embedding + CLS를 독립 VisualEncoder에 입력 | models/css.py: css_features; backbones/clip_l14.py: image_tokens, encode_tokens | **일치**, encoder 가중치 공유는 **추가 가정**. 평균 pooling으로 대체하지 않음. 독립 좌표/sequence trace 및 tiny encoder 참조 비교. 실제 L/14 adapter parity는 서버 항목. |
| (3) | phrase별 TextEncoder 출력 | data/phrases.py: encode_phrase_batch; backbones/clip_l14.py: encode_text | **일치**, parser/span 정책은 **추가 가정**. flatten/분할/padding이 각 phrase feature와 gradient를 보존함을 확인. NP/VP/PP parser 버전/모델은 실제 서버에서 기록 필요. |
| (4) | phrase-superpatch cosine S_ij | models/psm.py: PSM.forward | **수학적으로 동치**: 각 feature 정규화 후 행렬곱. 비영 feature scalar cosine oracle과 비교. F.normalize의 epsilon floor는 수치 정책. |
| (5) | patch 방향 합 -> phrase 방향 softmax | models/psm.py: PSM.forward | **수학적으로 동치**: sum(-1).softmax(dim=1). 유효 phrase만 분모에 포함. 독립 exp/sum 계산 및 가변 길이 padding 배제 확인. |
| (6) | z_j=sum_i omega_i*S_ij, p_j=sigmoid(gamma*z_j+b) | models/psm.py: PSM.forward | **일치**. 독립 scalar 가중합/확률 oracle. scale/bias 초기값 1/0은 **추가 가정**. |
| (7) | q_j=[p_j,1-p_j] | models/psm.py: log_q | **수학적으로 동치**: 로그 확률을 logsigmoid(logit), logsigmoid(-logit)로 직접 계산. p=1 근처의 log(1-p) 취소오차를 피함. |
| (8) | log(q)+Gumbel noise를 tau로 나누고 softmax | models/psm.py: F.gumbel_softmax | **수학적으로 동치**인 분포/연산. 실제 CPU PyTorch의 Exp(1) 샘플러를 읽고 동일 noise에서 scalar Eq8 oracle과 비교. G=-log(E), U=exp(-E)이므로 G=-log(-log(U)). 저자 RNG와 동일한 난수열을 주장하지 않음. |
| (9) | 이산 선택, backward는 soft Gumbel 경유 | models/psm.py: hard=True 및 [...,0] | ST 연산 **일치**, 클래스 표기는 **추가 가정**. 원문 Eq8은 k in {1,2}, Eq9는 argmax=0인 인덱스 불일치. 첫 클래스 p를 제거로 해석한다. 실제 hard 결과 및 scale/bias의 해석적 ST gradient oracle 통과. |
| (10) | softmax(QK^T/sqrt(dk)+log(1-M)^T)V | models/attention.py: gated_attention_weights; backbones/clip_l14.py: masked_block | 순전파 **수학적으로 동치**, hard 경계 미분은 **추가 가정**. 양의 keep 영역은 gradient도 동치. keep=0에서는 유리함수의 연속 확장 미분 후 ST Gumbel 연결. scalar visible-key sum, log-bias 참조, gradcheck 통과. |
| (11) | 마스크 적용 encoder로 f_Id 생성 | models/masked_visual_encoder.py: patch_mask, attention_keep, masked_visual_features; backbones/clip_l14.py: encode_tokens | 구조 **일치**, CLS 유지/모든 block 적용은 **추가 가정**. 그룹 마스크를 2D patch에 전달. native MHA+log bias를 각 layer에 적용한 독립 tiny 참조와 비교. |
| (12) | f_Id와 f_T의 원래 feature를 sine 계수로 합성 | models/dac.py: slerp, compose(global_fused) | **수정 후 일치**(비특이 영역). 이전 unit endpoint 보간 제거. 각도만 정규화. 평행/반대 방향 경계는 아래 **추가 가정**. |
| (13) | 보존 superpatch와 text cosine | models/dac.py: compose(similarity) | **수학적으로 동치**. vector cosine. 독립 scalar DAC oracle 내에서 확인. |
| (14) | alpha_base*(1-exp(sim_j)/max_i exp(sim_i)) | models/dac.py: adaptive_weights | **수학적으로 동치**인 exp(sim_j-max_sim). 최대값 범위를 보존 집합으로 읽은 것은 **추가 가정**. 가장 높은 similarity patch를 제거한 fixture로 전체 집합 max를 쓰지 않음을 검증. |
| (15) | superpatch와 text의 Slerp | models/dac.py: slerp, compose(local) | **수정 후 일치**(비특이 영역), Eq12와 동일한 raw-feature/경계 정책. 가변 weight와 non-unit feature 및 gradcheck 확인. |
| (16) | 보존 local feature 평균과 global의 lambda 가중합 | models/dac.py: compose | nonempty hard mask에서 **수학적으로 동치**. 빈 집합 global-only와 ST 가중합/count 미분은 **추가 가정**. scalar 집합 선택/평균으로 masked 및 inference 결과 비교. |
| (17) | L_align + L_diff + L_ratio | models/losses.py: all_losses | **일치**. 추가 가중치 없음. 독립 세 손실 합과 비교. |
| (18) | query->original target의 단방향 cosine contrastive loss | models/losses.py: alignment_loss; models/diffcomp.py: forward_train | CE 표현은 **수학적으로 동치**. 대칭 손실 없음. 온도 스케줄 공유는 **추가 가정**. target detach 없음(별도 검증). 독립 exp/log/sum 기준과 비교. |
| (19) | 가장 salient phrase와 제거 집합의 similarity를 음수 평균 | models/losses.py: difference_loss | nonempty hard mask에서 **수학적으로 동치**. 빈 집합 0, batch별 평균, argmax tie와 mask/count backward는 **추가 가정**. 제거 개수가 서로 다른 두 sample로 batch pooled mean과 구별해 검증. |
| (20) | (이미지별 mask 평균-rho)² | models/losses.py: ratio_loss | 이미지별 식은 **일치**, batch 산술평균은 **추가 가정**. batch 전체 mask 평균에 제곱하는 다른 연산을 쓰지 않음. scalar oracle 비교. |

주요 테스트 대응은 tests/test_equation_oracles.py의 test_eq01_02, test_eq03,
test_eq04_09, test_eq10, test_eq11, test_eq12_15, test_eq13_16, test_eq17_20 함수다.
기존 test_css.py, test_masked_visual_encoder.py, test_mask_gradient.py, test_temperature.py,
test_inference_no_psm.py도 함께 통과했다.

## Slerp 확정 내용 및 수정 전후 비교

각도는 theta=acos(dot(a,b)/(norm(a)*norm(b)))로 계산한다.
보간 합은 sin((1-w)*theta)/sin(theta)*a + sin(w*theta)/sin(theta)*b이며,
**a,b 자체를 단위 벡터로 바꾸지 않는다**. 출력도 추가로 단위 정규화하지 않는다.
이후 Eq18 또는 retrieval에서 cosine을 계산할 때의 정규화는 그대로 필요하다.

예시: a=[2,0,0], b=[0,3,0], w=0.4.

| 방식 | 결과 |
|---|---|
| endpoint를 단위 벡터로 정규화한 경우 | [0.8090169943749475, 0.5877852522924731, 0] |
| 원문 식 그대로 (현재 구현) | [1.618033988749895, 1.7633557568774194, 0] |

최대 성분 차이는 1.1755705045849463이다. 두 출력의 성분 비율도 다르므로
최종 cosine 정규화로 무조건 없어지는 단순한 전체 scale 차이가 아니다.
임의의 non-orthogonal/non-unit FP64 입력에서도 독립 oracle과 일치했고,
입력 양쪽과 weight에 대한 autograd.gradcheck가 통과했다.

이 결정을 '저자도 raw feature를 썼다'는 증거로 해석하면 안 된다.
**제공된 식을 문자 그대로 따르는 구현을 선택했다**는 뜻이다.

## 불명확한 설정과 예외 처리: 고정한 선택

아래 항목은 두 조건에 동일하게 적용한다. 명시되지 않은 설정을 논문 검증값으로 승격하지 않는다.

| 항목 | 고정한 선택 | 근거/한계 |
|---|---|---|
| Gumbel vs alignment tau | 같은 tau, 1.0 -> 0.1, 첫 절반 선형 감소 | 원문 기호가 같음. annealing 설명은 Gumbel에 대해서만 명시됨. 별도 alignment tau 값은 주어지지 않음. |
| 스케줄 세분화 | step/(total_steps-1), half progress에서 감소 완료 | epoch 기반 설명을 step 단위로 연속화한 선택. epoch 단위 계단식과는 다름. |
| Eq14 최대값 | 보존 superpatch에서만 계산 | 해당 절이 preserved-superpatch를 대상으로 함. i의 집합을 별도로 쓰지 않았다는 불확실성은 남음. |
| Fine-tuning | visual 마지막 12/24, text 12/12 | 개수는 Table1 명시. last 위치는 L/14에서 직접 명시하지 않음. larger CLIP-G의 last-block 설명은 간접 근거일 뿐이다. |
| 비-block 파라미터 | 최종 LN, projection, embedding, visual pre-LN, logit_scale 동결 | 논문이 해당 파라미터의 학습 여부를 정하지 않음. tiny 24/12 layer fixture로 설정 적용 확인. |
| 공유 encoder | global, CSS, masked image가 동일 backbone 가중치 사용 | 별도 image encoder를 추가한다는 근거 없음. |
| target branch | stop-gradient 없음 | 식/알고리즘에 detach 또는 teacher가 없음. 양쪽 gradient 확인. |
| PSM 초기값 | scale=1, bias=0 | 논문에 초기값 없음. 두 조건 동일. |
| hard mask 표기 | 첫 클래스 p -> removed, m=1 | Eq7와 m=1 제거 정의를 우선하여 Eq8/9 인덱스 불일치 해소. |
| attention hard 경계 | 정규화 key gate의 연속 확장 gradient -> ST Gumbel | log(0)을 직접 미분하지 않는 수치적 구현. positive gate는 원문 식과 gradient도 동치. |
| CLS/마스크 주입 | CLS keep=1, 모든 visual block의 key에 적용 | CLS 보존은 all-masked sample도 정의 가능하게 하는 선택. query token 삭제로 대체하지 않음. |
| Eq16/19 집합 미분 | ST mask로 가중한 합/count, count를 최소 1로 clamp | hard forward의 집합 평균은 유지. binary membership의 backward extension은 저자와 동일하다고 확정 불가. |
| salient phrase 선택 | argmax, tie는 첫 index, argmax에 gradient 없음 | Eq19의 이산 k* 정의. soft selection으로 바꾸지 않음. |
| batch reduction | Eq19/20 이미지별 값 산출 후 batch mean | scalar losses를 batch 목적함수로 만드는 선택. |
| 제거 집합이 비었을 때 | L_diff=0, 해당 항의 mask gradient도 0 | Eq19 분모 0 정의 없음. sample 자체를 버리거나 mask를 재추출하지 않음. |
| 보존 집합이 비었을 때 | valid feature 입력에서는 global-only DAC | Eq16 분모 0 정의 없음. sample/mask 재추출 없음. 비정상 feature 검증 오류가 우선할 수 있음. |
| Slerp 평행 | cosine >= 1-1e-6이면 비정규화 선형 극한 | theta=0 극한. 근접 영역에서는 수치 근사이며 출력 norm을 강제하지 않음. |
| Slerp 반대 방향 | cosine <= -1+1e-6의 interior weight는 오류 | 식이 정의되지 않거나 ill-conditioned. 임의 직교 경로를 만들지 않음. w=0/1은 원래 endpoint 반환. |
| Slerp 영벡터/비유한 값 | norm<1e-6 또는 NaN/Inf 오류 | cosine/Slerp가 정의되지 않거나 신뢰할 수 없는 입력. 일반 cosine 구현 F.normalize는 자체 epsilon floor를 사용. |
| parser | CoreNLP NP/VP/PP, nested span 유지, exact-text dedup | 추출 종류만 원문 명시. version/model 실제 값은 서버에서 고정해야 함. cache identity에 포함됨. |
| phrase가 없음 | 명시적 실패 | caption 대체/조용한 sample 제거 없음. |
| 전처리 | RGB, resize/center-crop, CLIP normalization, stochastic augmentation 없음 | 저자의 정확한 transform 정보는 확정되지 않음. 두 조건 동일. |
| 학습 상세 | FP32, 단일 장치, accumulation/scheduler/warmup 없음; AdamW 기본 betas/eps; seed42, drop_last | 논문 설정은 epoch 10, batch 64, lr 1e-6, wd 5e-5. 본 실험은 1 epoch, batch 16, gradient checkpointing으로 학습. |
| 데이터 표본 | 동일한 최종 manifest와 phrase cache | 본 실험은 CC3M 48,783쌍. 저자의 sample split과 같지 않음. |

paper_choices에 알고리즘 선택을 기록하고 validate_config가 정확한 정책값을 요구하도록 했다.
정책 문자열만 바꿔도 다른 알고리즘이 실행되는 것은 아니다. 다른 선택을 실험하려면 별도 코드,
테스트 및 revision이 필요하다. temperature/finetune 등 기존 설정도 전체 config fingerprint에 포함된다.

## Gumbel-Softmax와 attention 역전파의 실제 검증

Gumbel-Softmax는 제거하지도 대체하지도 않았다:
PSM은 실제 F.gumbel_softmax(log_q, tau=tau, hard=True, dim=-1)[...,0]을 사용한다.
수정된 attention 표현은 마스크 downstream에 있는 연산이며 Gumbel sampler와 다른 단계다.

두 경로를 각각 검증했다.

1. 실제 PSM의 고정 난수 mask와 독립 scalar Eq4-9 계산을 대조했다.
   두 클래스 확률을 math.log/exp로 계산하고, scale/bias의 ST derivative를
   y*(1-y)/tau 및 z*y*(1-y)/tau로 직접 계산했다.
   - scale gradient 오차: 2.7755575615628914e-17.
   - bias gradient 오차: 2.7755575615628914e-17.
   - reference는 production PSM/Slerp/loss 함수를 재사용하지 않는다.

2. 실제 Gumbel sampler를 mock하지 않은 alignment-only test:
   backbone 전체 동결, L_diff/L_ratio 제외, DAC에는 mask를 전달하지 않아 direct mask 경로 제거.
   남는 경로는 alignment -> masked visual encoder -> mask -> Gumbel -> PSM이다.
   - PSM bias gradient: -0.004146320587276985.
   - PSM scale gradient: 0.0027409795628343236.
   - 제거된 mask 위치의 최대 절대 gradient: 0.053181351762333406.
   - backbone parameter gradient는 없음. PSM gradient는 유한하고 0이 아님.

이 수치는 tiny fixture의 회귀 근거이지 실제 L/14 gradient 크기/성능 보장이 아니다.
hard mask 전체에 대한 finite difference가 ST gradient와 같아야 한다고 검사하지 않는다.
ST는 의도적으로 이산 forward의 진짜 미분 대신 soft relaxation derivative를 쓰기 때문이다.
연속 gate 영역에는 gradcheck 및 원문 log-bias gradient 참조를 사용했다.

## 두 조건의 동일성

기본 shipped config는 다음 세 leaf만 실제로 다르다:
backbone.source, backbone.checkpoint, backbone.identifier.

assert_config_parity가 허용하는 차이는 초기 가중치 metadata 다섯 항목
(source/checkpoint/identifier/sha256/ignored_checkpoint_prefixes) 및 runtime.output_dir뿐이다.
ignored_checkpoint_prefixes는 사전학습 전용 추가 key를 제외하는 loading metadata이며,
실제 로딩은 여전히 모든 필수 backbone key와 shape를 strict하게 요구한다.

나머지 **52개 leaf 각각을 변조하는 negative test**로 차이가 거부되는 것을 확인했다.
manifest/phrase 경로, device, seed, 온도, FT, CSS/PSM/DAC, optimizer,
revision/paper_choices를 조용히 다르게 만들 수 없다.
실제 서버에서 CLI override한 최종 두 config에도 parity 검사를 적용해야 한다.
개별 train 실행이 다른 실행의 config를 자동으로 찾아 비교하지는 않는다.
