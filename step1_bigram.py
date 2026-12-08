"""
Step 1: Bigram 언어 모델 + 학습 루프
=====================================
목표: Transformer 없이 "학습 루프"부터 완성한다.

Bigram 모델은 "바로 직전 글자 하나"만 보고 다음 글자를 예측한다.
  'h' 다음엔 'e'가 올 확률이 높다 → 이런 표 하나가 모델의 전부.

이 단계에서 만든 것들 (forward, loss, generate, 학습 루프)은
Step 5~6에서 Transformer로 그대로 재사용된다. 모델 내부만 바뀐다!

이 단계가 끝나면 다음 질문에 답할 수 있어야 한다:
  - logits가 무엇이고, 왜 shape이 (B, T, V)인가?
  - cross_entropy에 넣기 전에 왜 reshape이 필요한가?
  - 생성(generate)은 어떤 순서로 한 글자씩 만들어지나?

사용법:
  - 짜는 중: 클래스/함수 셀을 실행한 뒤, 아래쪽의 해당 check 셀을 실행해서 확인
    함수 안쪽 값을 보고 싶으면 breakpoint + F5 (Debug Console)
  - 다 짠 뒤: `python step1_bigram.py` → 처음부터 실행 + 학습 + self-check
"""

# %%
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from step0_data import decode, get_batch, vocab_size

torch.manual_seed(1337)

# %%
# ---------------------------------------------------------------------------
# 하이퍼파라미터
# ---------------------------------------------------------------------------
batch_size = 32
block_size = 8
max_steps = 3000
eval_interval = 300
eval_iters = 200
learning_rate = 1e-2
device = "cuda" if torch.cuda.is_available() else "cpu"


# %%
# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
class BigramLM(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        # TODO: (vocab_size x vocab_size) 크기의 lookup table 만들기
        #   힌트: nn.Embedding(num_embeddings, embedding_dim)
        #   의미: i번째 행 = "현재 글자가 i일 때, 다음 글자 각각에 대한 점수(logits)"
        #   생각해보기: 지금은 embedding_dim = vocab_size 인데, Transformer에선 이게 어떻게 바뀔까?
        self.token_embedding_table = None

    def forward(self, idx, targets=None):
        """
        idx:     (B, T)  정수 토큰
        targets: (B, T)  정답 토큰 (생성할 때는 None)

        반환:
          logits: (B, T, V)
          loss:   스칼라 (targets가 None이면 None)
        """
        # TODO: idx를 lookup table에 통과시켜 logits 얻기
        #   shape: (B, T) -> (B, T, V)
        logits = None

        if targets is None:
            loss = None
        else:
            # TODO: cross entropy loss 계산
            #   F.cross_entropy는 입력을 (N, V), 정답을 (N,) 으로 받는다.
            #   → logits를 (B*T, V)로, targets를 (B*T,)로 펴기
            #   힌트: logits.view(-1, V) 또는 logits.view(B*T, V)
            loss = None

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        """
        idx: (B, T) 시작 context
        한 글자씩 max_new_tokens번 예측해서 이어 붙인 (B, T + max_new_tokens) 반환
        """
        for _ in range(max_new_tokens):
            # TODO 1: 현재까지의 idx로 forward → logits (B, T, V)
            # TODO 2: 마지막 시점(time step)의 logits만 꺼내기 → (B, V)
            #   생각해보기: 왜 마지막 것만 필요할까?
            # TODO 3: softmax로 확률 분포로 바꾸기 → (B, V)
            # TODO 4: 그 분포에서 다음 토큰 하나 샘플링 → (B, 1)
            #   힌트: torch.multinomial(probs, num_samples=1)
            # TODO 5: idx 뒤에 이어 붙이기 → (B, T+1)
            #   힌트: torch.cat(..., dim=1)
            raise NotImplementedError
        return idx


# 확인: 이 셀 실행 → 아래 "check: model 생성" 셀 → "check: shape / 초기 loss" 셀

# %%
# ---------------------------------------------------------------------------
# 평가: train/val loss를 여러 배치 평균으로 추정
# ---------------------------------------------------------------------------
@torch.no_grad()
def estimate_loss(model):
    """
    배치 하나의 loss는 노이즈가 커서, eval_iters개 배치의 평균을 낸다.
    반환: {"train": float, "val": float}
    """
    out = {}
    model.eval()  # 지금 모델엔 영향 없지만, 나중에 Dropout이 들어가면 중요해짐
    for split in ["train", "val"]:
        # TODO: eval_iters번 get_batch → model → loss 를 모아 평균 내기
        #   힌트: loss.item() 으로 파이썬 float 꺼내기
        out[split] = None
    model.train()
    return out


# %%
# ---------------------------------------------------------------------------
# 학습 루프
# ---------------------------------------------------------------------------
def train(model):
    # TODO: AdamW optimizer 만들기
    #   힌트: torch.optim.AdamW(model.parameters(), lr=learning_rate)
    optimizer = None

    for step in range(max_steps):
        if step % eval_interval == 0 or step == max_steps - 1:
            losses = estimate_loss(model)
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f}")

        # TODO: 학습 한 스텝 (PyTorch 학습의 기본 4줄)
        #   1. 배치 가져오기 (train split), device로 옮기기
        #   2. forward → loss
        #   3. 이전 gradient 지우기
        #      힌트: optimizer.zero_grad(set_to_none=True)
        #      생각해보기: 이걸 안 하면 어떻게 될까?
        #   4. backward → optimizer step
        raise NotImplementedError


# %%
# ---------------------------------------------------------------------------
# Self-check & 실행: 셀 단위로 하나씩 실행하거나, `python step1_bigram.py` 로 전부 실행
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # --- check: model 생성 (__init__ TODO) ---
    # 클래스 코드를 고쳤으면 클래스 셀을 다시 실행한 뒤 이 셀도 다시 실행해야 반영된다.
    model = BigramLM(vocab_size).to(device)
    print(model)

# %%
if __name__ == "__main__":
    # --- check: shape / 초기 loss (forward TODO) ---
    xb, yb = get_batch("train", block_size, batch_size)
    xb, yb = xb.to(device), yb.to(device)
    logits, loss = model(xb, yb)
    assert logits.shape == (batch_size, block_size, vocab_size), f"logits shape: {logits.shape}"
    print(f"✅ logits shape {tuple(logits.shape)}")

    # 학습 전 모델은 "아무것도 모르는" 상태 → 모든 글자를 대략 균등 확률 1/V로 예측해야 한다.
    # 그때 cross entropy = -ln(1/V) = ln(V)
    expected = math.log(vocab_size)
    print(f"   초기 loss {loss.item():.4f}  (기대값 ln({vocab_size}) = {expected:.4f})")
    assert abs(loss.item() - expected) < 1.0, "초기 loss가 ln(V)와 너무 다름"
    print("✅ 초기 loss")

# %%
if __name__ == "__main__":
    # --- check: 학습 전 생성 (generate TODO) ---
    start = torch.zeros((1, 1), dtype=torch.long, device=device)  # 0번 토큰 = '\n' 으로 시작
    out = model.generate(start, max_new_tokens=100)
    assert out.shape == (1, 101), f"generate 출력 shape: {out.shape}"
    print("✅ generate")
    print("\n--- 학습 전 생성 ---")
    print(decode(out[0].tolist()))

# %%
if __name__ == "__main__":
    # --- 학습 (estimate_loss, train TODO) ---
    print("--- 학습 ---")
    train(model)

    losses = estimate_loss(model)
    assert losses["val"] < 2.7, "학습 후 val loss가 2.7 아래로 내려가야 함"
    print("✅ 학습됨")

# %%
if __name__ == "__main__":
    # --- 학습 후 생성 ---
    out = model.generate(start, max_new_tokens=300)
    print(decode(out[0].tolist()))

    print("\n🎉 Step 1 완료!")

# %%
# ---------------------------------------------------------------------------
# 생각해볼 질문 (notes.md에 정리)
# ---------------------------------------------------------------------------
# Q1. 학습 후 loss가 약 2.5 근처에서 더 안 내려간다. 왜 bigram 모델에는 한계가 있을까?
#     (힌트: forward에서 idx[:, t]를 예측할 때 idx[:, :t]의 정보를 쓰고 있나?)
# Q2. generate에서 매번 전체 idx를 forward하지만 마지막 logits만 쓴다.
#     bigram에선 낭비인데, Transformer에선 왜 전체 context가 필요해질까?
# Q3. 학습 후 생성된 텍스트가 '단어 같은 모양'은 있는데 의미가 없다. 무엇이 부족한가?
#     → 이 질문의 답이 Step 2 (self-attention)의 동기다.
