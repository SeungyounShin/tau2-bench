# tau2.self_improving

`tau2-bench`에서 생성된 trajectory(run JSON)를 입력으로 받아, **30개 단위로 묶어서 reflection(프롬프트 개선 메모)**을 자동 생성하는 유틸입니다.

## 무엇을 하나요?
- `data/simulations/*.json` (tau2 run 결과)에서 `simulations[].messages`를 읽습니다.
- **정답/오답(평가 기준)을 모른다고 가정**하고, 대화/툴 사용 패턴만 보고 프롬프트 개선점을 도출합니다.
- 매 N개(기본 30개)마다 reflection을 생성해 `out_dir`에 저장합니다.

## 실행 예시

```bash
cd /home/robin/tau2-bench
source .venv/bin/activate

tau2 check-data

python3 -m tau2.self_improving.write_reflections \
  --run-file /home/robin/tau2-bench/data/simulations/airline_train_run_gpt-41.json \
  --out-dir /home/robin/tau2-bench/outputs/self_improving/airline_train_run_gpt-41 \
  --chunk-size 30 \
  --reflection-model gpt-4.1 \
  --reflection-model-args '{"temperature":0.2}' \
  --max-msg-chars 600 \
  --max-traj-chars 6000
```

## reflection → improved system prompt 적용

`write_reflections`가 생성한 `reflections/chunk_*.json`를 읽어서,
`proposed_system_prompt_patch`를 **기존 system prompt(instructions 영역)**에 누적 적용한 결과를 저장합니다.

```bash
python3 -m tau2.self_improving.apply_reflections \
  --run-file /home/robin/tau2-bench/data/simulations/airline_train_run_gpt-41.json \
  --reflections-dir /home/robin/tau2-bench/outputs/self_improving/airline_train_run_gpt-41/reflections \
  --out-dir /home/robin/tau2-bench/outputs/self_improving/airline_train_run_gpt-41/improved \
  --mode cumulative
```

## 출력
- `out-dir/reflections/chunk_000.json` 같은 파일들이 생성됩니다.
 - `out-dir/improved/improved_prompts/after_chunk_000.txt` 같은 improved system prompt 파일들이 생성됩니다.

## reflection merge → rewrite 방식(권장)

patch를 무한히 누적하면 instruction이 길어져서 성능이 떨어질 수 있습니다.
대신:
1) reflection들을 LLM으로 **merge/dedup** 해서 핵심 insights만 만들고  
2) 그 insights를 기반으로 `<instructions>`를 **한 번에 rewrite** 하는 방식을 제공합니다.

### 1) merge reflections → merged_insights.json

```bash
python3 -m tau2.self_improving.merge_reflections \
  --reflections-dir /home/robin/tau2-bench/outputs/self_improving/airline_train_run_gpt-41_per_sim/reflections \
  --out-file /home/robin/tau2-bench/outputs/self_improving/airline_train_run_gpt-41_per_sim/merged_insights.json \
  --merge-model gpt-4.1 \
  --merge-model-args '{"temperature":0.2}' \
  --batch-size 10
```

### 2) rewrite system prompt from merged insights

```bash
python3 -m tau2.self_improving.rewrite_system_prompt \
  --run-file /home/robin/tau2-bench/data/simulations/airline_train_run_gpt-41.json \
  --merged-insights /home/robin/tau2-bench/outputs/self_improving/airline_train_run_gpt-41_per_sim/merged_insights.json \
  --out-dir /home/robin/tau2-bench/outputs/self_improving/airline_train_run_gpt-41_per_sim/rewritten \
  --rewrite-model gpt-4.1 \
  --rewrite-model-args '{"temperature":0.2}' \
  --max-instruction-lines 18
```


