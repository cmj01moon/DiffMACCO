# DiffMACCO

**DiffComp on a MACCO backbone for zero-shot composed image retrieval (ZS-CIR)**

DiffMACCO는 zero-shot composed image retrieval 방법인 DiffComp(*Self-guided Semantic Inspection for Zero-Shot Composed Image Retrieval*, CVPR 2026)의 CLIP backbone을, compositional understanding을 강화한 MACCO(*Cross-Modal Masked Compositional Concept Modeling for Enhancing Visio-Linguistic Compositionality*, ACL 2026) CLIP encoder로 교체한 연구입니다. 실험 변수는 **backbone initialization 하나**입니다. DiffComp 구조, 학습 데이터, hyperparameter, 평가 절차는 두 조건에서 모두 같습니다.

- **DiffComp**: OpenAI CLIP ViT-L/14 + DiffComp
- **DiffMACCO**: MACCO CLIP ViT-L/14 + DiffComp

이 코드는 DiffComp 논문과 supplementary를 따라 다시 구현한 것입니다. 공식 DiffComp 코드가 아닙니다.

## Method

![DiffMACCO method](docs/method.png)

- **CSS (Comprehensive Spatial Sampling)**: 224×224 image의 16×16 patch grid를 S=4 기준으로 묶어 16개의 super-patch를 만듭니다. 각 super-patch는 CLS token과 함께 원래 위치를 유지한 채 visual encoder로 따로 encoding합니다.
- **PSM (Phrase-guided Semantic Masking)**: caption에서 CoreNLP로 NP·VP·PP phrase를 뽑습니다. phrase와 super-patch 사이의 cosine similarity로 salience를 계산합니다. 학습 가능한 scale/bias, straight-through Gumbel-Softmax로 binary mask를 만들고(목표 비율 ρ=0.7), log-bias attention으로 masked image를 encoding합니다.
- **DAC (Difference-Aware Composition)**: 보존된 super-patch와 modification text를 Slerp로 합성합니다. text와 가까운 영역일수록 visual 비중을 낮춥니다(α_base=0.8). 그 결과를 global feature와 섞어(λ=0.4) composed query를 만듭니다.
- **Loss**: L = L_align + L_diff + L_ratio. Gumbel temperature τ는 학습 전반부 동안 1.0에서 0.1로 annealing합니다.
- **Inference**: PSM 없이 reference image의 global feature, CSS feature, modification text만으로 DAC query를 만들고, gallery image의 global feature와 cosine similarity로 검색합니다.

식 (1)–(20)과 코드의 대응, 논문에 명시되지 않은 부분의 처리는 [docs/EQUATIONS.md](docs/EQUATIONS.md)에 정리되어 있습니다.

## Experimental setup

| 항목 | 설정 |
|---|---|
| Backbone | CLIP ViT-L/14 (OpenAI / MACCO), image 224 |
| 학습 데이터 | CC3M image–caption 48,783쌍 |
| 학습 | 1 epoch, batch 16, AdamW, lr 1e-6, weight decay 5e-5, seed 42, FP32, gradient checkpointing |
| 학습 parameter | visual 마지막 12 block, text 12 block 전체, PSM scale/bias |
| 고정 parameter | patch/token/position embedding, final LayerNorm, projection, logit scale |
| 평가 | FashionIQ val (Dress / Shirt / TopTee) R@10·R@50, CIRCO val mAP@5·10·25·50 |

- **FashionIQ**: query마다 주어진 두 modification caption을 이어 붙여 사용합니다.
- **공통**: reference image는 검색 후보에서 제외합니다.

두 config([configs/train_clip_l14.yaml](configs/train_clip_l14.yaml), [configs/train_macco_l14.yaml](configs/train_macco_l14.yaml))는 `backbone` 항목과 출력 경로만 다릅니다.

## Results

표의 값은 모두 백분율(%)입니다.

### FashionIQ (R@10 / R@50)

| Method | Backbone | Dress | Shirt | TopTee | Average |
|---|---|:---:|:---:|:---:|:---:|
| DiffComp | CLIP ViT-L/14 | 7.04 / 20.03 | 11.29 / 22.52 | 12.70 / 26.87 | 10.34 / 23.14 |
| **DiffMACCO (ours)** | MACCO ViT-L/14 | **19.14 / 40.31** | **22.62 / 39.21** | **24.48 / 43.50** | **22.08 / 41.00** |
| Δ | | +12.10 / +20.28 | +11.33 / +16.69 | +11.78 / +16.63 | +11.74 / +17.86 |

### CIRCO (mAP@K)

| Method | Backbone | mAP@5 | mAP@10 | mAP@25 | mAP@50 |
|---|---|:---:|:---:|:---:|:---:|
| DiffComp | CLIP ViT-L/14 | 8.14 | 8.53 | 9.56 | 10.10 |
| **DiffMACCO (ours)** | MACCO ViT-L/14 | **14.80** | **15.31** | **16.53** | **17.11** |
| Δ | | +6.66 | +6.78 | +6.97 | +7.01 |

### Ablation study

| Variant | FIQ R@10 | FIQ R@50 | CIRCO mAP@5 | CIRCO mAP@50 |
|---|:---:|:---:|:---:|:---:|
| DiffComp (CLIP) | 10.34 | 23.14 | 8.14 | 10.10 |
| Frozen DiffMACCO | 14.72 | 30.85 | 12.57 | 14.78 |
| WordDiffComp | 14.27 | 29.88 | 10.15 | 12.49 |
| **Full DiffMACCO** | **22.08** | **41.00** | **14.80** | **17.11** |

- **Frozen DiffMACCO**: MACCO backbone에 DiffComp inference 구조(CSS, DAC)만 적용하고 학습은 하지 않은 모델입니다.
- **WordDiffComp**: PSM의 masking 단위를 phrase 대신 word로 바꾼 모델입니다.
- 학습 없이 backbone만 MACCO로 바꿔도 학습된 DiffComp(CLIP)보다 높습니다. 여기에 DiffComp 목적 함수로 adaptation하면 FashionIQ R@10/R@50이 7.36/10.15%p 더 오릅니다.
- phrase 단위 masking은 word 단위보다 FashionIQ R@10/R@50에서 7.81/11.12%p, CIRCO mAP@5에서 4.65%p 높습니다.

### 결과 파일

| 폴더 | 내용 |
|---|---|
| `runs/diffcomp_clip_l14` | DiffComp (CLIP) |
| `runs/diffcomp_macco_l14` | DiffMACCO |
| `runs/zeroshot_clip` | 학습하지 않은 CLIP + DAC inference |
| `runs/zeroshot_macco` | Frozen DiffMACCO |

- 각 폴더에 category별 결과가 담긴 `results.csv`와 `results.json`이 있습니다.
- checkpoint(`last.pt`)는 용량 때문에 repo에 포함하지 않습니다.

## Repository layout

```text
configs/            train_{clip,macco}_l14.yaml (실험 config), diffcomp_*.yaml (논문 설정 config, test용)
src/diffmacco2/
  backbones/        OpenCLIP ViT-L/14 adapter, checkpoint loading, fine-tuning scope
  data/             CC3M manifest, CoreNLP phrase 추출과 cache
  models/           CSS, PSM, masked visual encoder, DAC, losses, DiffComp 통합
  training/         trainer (optimization, logging, resume)
  evaluation/       FashionIQ / CIRR / CIRCO dataset, retrieval, metrics
  utils/            config 검증, seed, temperature schedule, checkpoint, cache
scripts/            train.py, evaluate_benchmarks.py, precompute_cc3m_phrases.py, inspect_backbone.py, ...
slurm/              SLURM 학습·평가 script
tests/              CPU unit test (식 단위 oracle, gradient, resume 등)
runs/               실험별 결과
docs/               method figure, 식–코드 대응
```

## Usage

```bash
pip install -e '.[test]'
python -B scripts/run_local_tests.py
```

학습과 평가 (config 안의 checkpoint·데이터 경로를 환경에 맞게 바꾼 뒤 실행):

```bash
python scripts/precompute_cc3m_phrases.py --manifest "$TRAIN_MANIFEST" --output phrases.json \
  --endpoint "$CORENLP_URL" --parser-version "$CORENLP_VERSION" --parser-model "$CORENLP_MODEL" --allow-server-paths

python scripts/train.py --config configs/train_macco_l14.yaml --output-dir runs_local/macco/train --allow-server-paths

python scripts/evaluate_benchmarks.py --checkpoint runs_local/macco/train/last.pt --name macco \
  --output-dir runs_local/macco/eval \
  --fashioniq-root "$FIQ_IMAGES" --fashioniq-annotations "$FIQ_ANN" \
  --circo-root "$CIRCO_IMAGES" --circo-listing "$CIRCO_LISTING" --circo-annotations "$CIRCO_VAL_JSON"
```

- `--checkpoint` 대신 `--config`를 주면 학습하지 않은 backbone에 DAC inference만 적용해 평가합니다(Frozen 결과).
- SLURM에서는 `sbatch -J <name> slurm/train_eval.sbatch configs/<config>.yaml <name>`로 실행합니다.

## References

- Zhang et al., *Self-guided Semantic Inspection for Zero-Shot Composed Image Retrieval*, CVPR 2026.
- *Cross-Modal Masked Compositional Concept Modeling for Enhancing Visio-Linguistic Compositionality*, ACL 2026.
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
- [OpenCLIP](https://github.com/mlfoundations/open_clip), [CIRCO](https://github.com/miccunifi/CIRCO), [FashionIQ](https://github.com/XiaoxiaoGuo/fashion-iq).
