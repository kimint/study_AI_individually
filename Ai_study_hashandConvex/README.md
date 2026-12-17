# 해시 서명으로 "저장한 적 없음"을 아는 고정 크기 기억

긴 글을 읽는 언어 모델의 어텐션은 글이 길어질수록 기억 용량도 계속 커집니다.
글을 **고정된 크기의 행렬**로 압축하면 용량은 일정해지지만, 글에 없던 내용을 물어도 그럴듯한 답을 지어내기 쉽습니다.

> 키를 저장할 때 **짧은 해시 서명을 함께 묶어 두면**, 나중에 "이 키는 저장한 적이 있는가"를 확인할 수 있지 않을까?

    쓰기 :  W += k vᵀ          (값 저장)
            S += k s(k)ᵀ       (같은 키에 해시 서명 s(k) 도 저장)
    읽기 :  qᵀW                (값)
            <qᵀS, s(q)>        (서명이 맞으면 크고, 저장한 적 없으면 0 에 가깝다)

서명 점수는 두 곳에 씁니다. 여러 기억 중 **어느 것을 읽을지** 고르고, **답을 모른다고 할지** 판단합니다.

## 한눈에 보는 결과

작은 언어 모델(4층, 폭 256)에게 실제 영어 문장 사이에 숨긴 사실을 읽히고 질문했습니다.
사실 96개, 시드 3개 평균입니다.

| 방법 | 있는 사실을 맞힘 | 없는 사실을 지어냄 (두 사람 이름을 섞은 질문) | 기억 크기 (실수 개수) |
|---|---|---|---|
| 보통 어텐션 (softmax) | 100.0% | 0.1% | 1,966,080 (글 길이에 비례) |
| 행렬 하나로 합침 (single) | 95.1% | 18.4% | 122,880 |
| MERLIN 방식 점수 (merlin) | 96.7% | 16.7% | 126,720 |
| MERLIN 점수를 다음 층에도 전달 (merlin_sig) | 96.5% | 15.1% | 126,720 |
| **해시 서명 (hash)** | **98.1%** | **5.5%** | 122,880 |

보통 어텐션의 1/16 용량으로, 비슷한 크기의 다른 방법보다 없는 사실을 지어내는 비율이 낮았습니다.

## 알게 된 점과 한계

- **효과는 대부분 "어느 기억을 읽을지 고르는 것"에서 나왔다.** 점수를 고르는 데만 써도(`hash_route`) 지어내는 비율이 4.9%로 비슷했다.
  반대로 고르지 않고 다음 층에 전달만 하면(`hash_signal`) 맞히는 비율이 73.4% ± 16.0 으로 떨어지고 불안정했다.
- **보통 어텐션을 이기지는 못한다.** 용량을 줄이는 대신 정확도를 조금 잃는다.
- 일반 문장의 다음 단어 예측 손실은 4.72 로 보통 어텐션(4.53)보다 나쁘고, 시드마다 차이(± 0.10)도 크다.
- 키를 만드는 신경망이 강하면 격차가 줄어든다. 단순 회상 과제에서 512쌍을 저장했을 때, 선형 인코더에서는 hash 90.3% 대 single 58.6% 였지만
  MLP 인코더에서는 96.7% 대 97.6% 로 single 이 조금 높았다. 없는 키를 구분하는 능력(AUC)은 두 경우 모두 hash 가 single 보다 높았다.
- 질문과 사실은 정해진 문장 틀로 만든 것이고, 모델도 작다. 큰 모델과 실제 질문에서도 같을지는 시험하지 않았다.
- `merlin` 은 논문의 점수 계산식만 가져와 단순한 선형 어텐션 위에 얹은 것이다. **논문을 재현한 결과가 아니므로** 논문의 성능으로 읽으면 안 된다.

전체 표: [회상 과제](results/summary.txt), [언어 모델](results_lm/summary.txt), [절제 실험](results_lm_ablation/summary.txt)

## 참고한 연구

- Hwang et al., [Multi-State Linear Attention with Generalized Second-Order Routing](https://arxiv.org/abs/2610.37645) (MERLIN, 2026): 비교 대상으로 삼은 점수 계산 방식

## 실행

    cd Ai_study_hashandConvex
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

    python lm_data.py      # 글 자료 만들기 (처음 한 번, 테스트에도 필요)
    python -m pytest
    python train.py        # 회상 과제   -> results/
    python train_lm.py     # 언어 모델   -> results_lm/
    python train_lm.py --methods hash_route hash_signal --out results_lm_ablation

Python 3.14, WSL Ubuntu, RTX 4070 에서 실행했습니다.

`lm_data.py` 는 Linux 에 설치된 Python, Vim, Perl 문서에서 문장을 모읍니다. 원문의 라이선스가 서로 달라 모은 글(`data/filler.txt`)은 저장소에 넣지 않았습니다.
설치된 문서 버전에 따라 글이 달라져 수치도 조금 다를 수 있습니다. 학습된 모델 파일(`.pt`)도 용량 때문에 뺐습니다.

## 파일

- `hash_memory.py` 기억 방식 8가지와 회상 모델
- `task.py`, `train.py` 회상 과제와 학습
- `lm_model.py` 기억으로 어텐션을 대신한 작은 언어 모델
- `lm_data.py`, `train_lm.py` 사실을 숨긴 글 만들기와 학습
- `test_hash_memory.py`, `test_lm.py` 테스트
