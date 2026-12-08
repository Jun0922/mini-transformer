# mini-transformer

Transformer(decoder-only, GPT 스타일)를 바닥부터 직접 구현하며 한 줄씩 이해하기.

## 진행 방식

- 각 `stepN_*.py` 파일의 `TODO`를 채운다.
- 파일을 실행하면 맨 아래 `__main__`의 **self-check**가 돌아간다. `✅`가 다 뜨면 다음 단계로 넘어간다.
- 각 파일 끝의 **생각해볼 질문**에 대한 답을 `notes.md`에 정리한다.

```bash
pip install torch          # 처음 한 번
python step0_data.py
python step1_bigram.py
```

## 로드맵

- [ ] **Step 0** `step0_data.py`: 텍스트 → 정수 시퀀스, 배치 만들기
- [ ] **Step 1** `step1_bigram.py`: Bigram 모델 + 학습 루프 (아직 Transformer 없음)
- [ ] **Step 2** `step2_attention.py`: Single-head self-attention (Q/K/V, √d 스케일링, causal mask)
- [ ] **Step 3**: Multi-head attention
- [ ] **Step 4**: FFN + Residual + LayerNorm → Block
- [ ] **Step 5**: Positional embedding + Block 쌓기 → 전체 모델
- [ ] **Step 6**: 학습 + 텍스트 생성
- [ ] **Step 7**: Ablation 실험 (부품을 하나씩 빼 보며 무엇이 망가지는지 관찰)
- [ ] **이후**: 시각화 (attention heatmap, loss 곡선, embedding 등)

## Shape 표기 규칙

| 기호 | 의미 |
|---|---|
| `B` | batch size (한 번에 처리하는 시퀀스 수) |
| `T` | time / sequence length (= block_size, context 길이) |
| `C` | channels (embedding 차원, d_model) |
| `V` | vocab size |
