"""
Step 0: 데이터 준비
====================
목표: 텍스트를 모델이 먹을 수 있는 정수 텐서로 바꾸고, 학습용 배치 (x, y)를 만든다.

이 단계가 끝나면 다음 질문에 답할 수 있어야 한다:
  - 모델 입력 x와 정답 y는 어떤 관계인가?
  - (B, T) shape에서 B와 T는 각각 무엇인가?

사용법:
  - 짜는 중: `# %%` 셀 위에서 Shift+Enter → 그 셀만 실행 (VS Code Interactive Window)
    셀 끝에 변수 이름만 적으면 값이 출력된다. 예) chars[:10]
  - 다 짠 뒤: `python step0_data.py` → 처음부터 실행 + self-check
"""

# %%
import torch

torch.manual_seed(1337)

# %%
# ---------------------------------------------------------------------------
# 1. 텍스트 읽기
# ---------------------------------------------------------------------------
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 확인해보기: len(text), print(text[:200])

# %%
# ---------------------------------------------------------------------------
# 2. Vocabulary 만들기 (글자 단위 tokenizer)
# ---------------------------------------------------------------------------
# TODO: text에 등장하는 모든 "고유한 글자"를 정렬된 리스트로 만들기
#   힌트: set() 과 sorted()
chars = None
vocab_size = None  # TODO: chars의 길이

# TODO: 글자 <-> 정수 매핑 딕셔너리 두 개 만들기
#   stoi: "string to int"  예) {'\n': 0, ' ': 1, '!': 2, ...}
#   itos: "int to string"  예) {0: '\n', 1: ' ', 2: '!', ...}
#   힌트: enumerate(chars)
stoi = None
itos = None

# 확인해보기: ''.join(chars), vocab_size, stoi['a']


# %%
def encode(s: str) -> list[int]:
    """문자열 -> 정수 리스트.  'hi' -> [46, 47]"""
    # TODO
    raise NotImplementedError


def decode(ids: list[int]) -> str:
    """정수 리스트 -> 문자열.  [46, 47] -> 'hi'"""
    # TODO
    raise NotImplementedError


# 확인해보기: encode("hi"), decode(encode("hi"))

# %%
# ---------------------------------------------------------------------------
# 3. 전체 텍스트를 하나의 긴 정수 텐서로
# ---------------------------------------------------------------------------
# TODO: encode(text)를 torch.long 타입 1차원 텐서로 만들기
#   shape: (전체 글자 수,)
#   힌트: torch.tensor(..., dtype=torch.long)
data = None

# TODO: 앞 90%는 train, 뒤 10%는 val로 나누기
#   생각해보기: 왜 랜덤으로 섞지 않고 앞/뒤로 자를까?
n = None
train_data = None
val_data = None

# 확인해보기: data.shape, data[:20], decode(data[:20].tolist())


# %%
# ---------------------------------------------------------------------------
# 4. 배치 만들기
# ---------------------------------------------------------------------------
def get_batch(split: str, block_size: int, batch_size: int):
    """
    data에서 랜덤 위치 batch_size개를 골라, 길이 block_size짜리 조각을 잘라온다.

    반환:
      x: (B, T)  입력
      y: (B, T)  정답 = x를 한 칸 오른쪽으로 민 것

    예시 (block_size=4):
      원문 조각: "First"
      x = "Firs"
      y = "irst"
      → x[:, t] 까지 봤을 때 맞춰야 할 다음 글자가 y[:, t]
    """
    d = train_data if split == "train" else val_data

    # TODO: 0 ~ (len(d) - block_size - 1) 사이에서 시작 위치 batch_size개를 랜덤으로 뽑기
    #   힌트: torch.randint(high, (batch_size,))
    #   생각해보기: 왜 len(d) - block_size 까지만 뽑아야 할까? (y는 어디까지 필요한가?)
    ix = None

    # TODO: 각 시작 위치 i에서 x는 d[i : i+block_size], y는 d[i+1 : i+block_size+1]
    #   리스트로 모은 뒤 torch.stack 으로 (B, T) 텐서 만들기
    x = None
    y = None
    return x, y


# 확인해보기: x, y = get_batch("train", 8, 4); x; y

# %%
# ---------------------------------------------------------------------------
# Self-check: 각 셀은 위의 해당 TODO를 채운 뒤 따로 실행해도 된다.
# `if __name__ == "__main__"` 은 다른 파일에서 import할 때 이 부분이 실행되지 않게 막는다.
# (Interactive Window에서는 __name__ == "__main__" 이라 그대로 실행됨)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # --- check: vocab (2번 TODO) ---
    print(f"전체 글자 수: {len(text):,}")
    print(f"vocab_size : {vocab_size}")
    print(f"vocab      : {''.join(chars)!r}")
    assert vocab_size == 65, "Tiny Shakespeare의 vocab은 65개여야 함"
    print("✅ vocab")

# %%
if __name__ == "__main__":
    # --- check: encode/decode ---
    s = "Hello, world!"
    assert decode(encode(s)) == s, "decode(encode(s)) 가 원래 문자열과 같아야 함"
    print(f"✅ encode/decode  {s!r} -> {encode(s)}")

# %%
if __name__ == "__main__":
    # --- check: data 텐서 + split (3번 TODO) ---
    assert data.dtype == torch.long and data.ndim == 1
    assert len(train_data) + len(val_data) == len(data)
    print(f"✅ train/val split  train={len(train_data):,}  val={len(val_data):,}")

# %%
if __name__ == "__main__":
    # --- check: get_batch (4번 TODO) ---
    B, T = 4, 8
    x, y = get_batch("train", block_size=T, batch_size=B)
    assert x.shape == (B, T) and y.shape == (B, T), f"shape이 (B, T)=({B}, {T})여야 함, 지금 {x.shape}"
    assert torch.equal(x[:, 1:], y[:, :-1]), "y는 x를 한 칸 민 것이어야 함"
    print("✅ get_batch")

    # 학습 샘플이 실제로 어떻게 생겼는지 눈으로 보기
    print("\n--- 첫 번째 시퀀스에 담긴 학습 예제들 ---")
    for t in range(T):
        context = x[0, : t + 1].tolist()
        target = y[0, t].item()
        print(f"  입력 {decode(context)!r:12s} -> 정답 {decode([target])!r}")

    print("\n🎉 Step 0 완료!")

# %%
# ---------------------------------------------------------------------------
# 생각해볼 질문 (notes.md에 정리)
# ---------------------------------------------------------------------------
# Q1. (B, T) 배치 하나에는 학습 예제가 몇 개 들어 있나? (위 출력 참고)
# Q2. 글자 단위 대신 단어 단위 tokenizer를 쓰면 vocab_size와 시퀀스 길이는 어떻게 변할까?
#     GPT 같은 모델은 왜 그 중간(BPE, subword)을 쓸까?
# Q3. train/val을 랜덤 섞기가 아니라 앞/뒤로 나눈 이유는?
