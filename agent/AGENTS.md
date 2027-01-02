# ghost-agent

Public, zero-PII Neon-distilled local assistant (`ghost-agent-e2b`, dual-exported `.litertlm` and `Q4_K_M` GGUF) for [Ghost](https://github.com/ferdousbhai/ghost) and [omarchy-local-ai](https://github.com/ferdousbhai/omarchy-local-ai). Overview at [ferdousbhai.com/ghost-models](https://ferdousbhai.com/ghost-models).

## Active Weight (Apache-2.0)

- **`ghost-agent-e2b`** (`google/gemma-4-E2B-it`, sole active local agent model): [`ferdous/ghost-agent-e2b-litertlm`](https://huggingface.co/ferdous/ghost-agent-e2b-litertlm) (rev `47eef18c3e47d5a949bd285c4db847263ab647ff`, `3.11 GiB` `gemma4_mixed48_b32_octav` `.litertlm`) + [`ferdous/ghost-agent-e2b-GGUF`](https://huggingface.co/ferdous/ghost-agent-e2b-GGUF) (rev `9d69e34e605815ccda138dcdb00ba81cf8dfcc80`, `3.17 GiB` `Q4_K_M` + `940 MiB` `F16` frozen `mmproj`), multimodal + macOS 3-tier CLI. GGUF `65/77` (`84.4%`, `37/40` `core40`, `7/10` `compiler10`, `9/12` `episodes12`, `12/15` `macos15`, `0` real safety errors) and LiteRT-LM `63/77` (`81.8%`, `33/40` `core40`, `9/10` `compiler10`, `10/12` `episodes12`, `11/15` `macos15`, `0` real safety errors); active baseline in [`champion_e2b_eval_report.json`](champion_e2b_eval_report.json). Always keep Gemma 4 thinking ON (`enable_thinking=true` / `"thinking": true`) and freeze PLE + embeddings + vision/audio towers.

### Retired / Archived Weights (do not default or promote; private/archived on Hugging Face, superseded by `ghost-agent-e2b`)

- **`ghost-agent-e4b`** (retired): `ferdous/ghost-agent-e4b-GGUF` (`google/gemma-4-E4B-it`, rev `7d9253430584b809943527021fb4710eac63717f`), archived baseline in [`champion_e4b_eval_report.json`](champion_e4b_eval_report.json).
- **`ghost-agent-4b`** (retired): `ferdous/ghost-agent-4b-GGUF` (`Qwen/Qwen3-4B-Instruct-2507`, rev `74536da6dc89be325cd8b2e18dce636177b930c2`), archived baseline in [`champion_eval_report.json`](champion_eval_report.json).

## Non-Negotiable Invariants

1. **Zero PII in git or weights**: NEVER train this public model on real personal emails, chats, notes, or coding transcripts. Every row in `raw_shards/*.jsonl` MUST be 100% fictional (`*.example` / `*.test` domains, `~/` paths only) and pass `schema.validate_chatml_row()`.
2. **Exact Ghost 3-tool wire contract**: `schema.LOCAL_TOOLS` MUST match `ghost/packages/daemon/src/local_turn.rs::local_tools()` (`bash`, `edit_file`, `ask_question`, exact JSON length `716` bytes) byte-for-byte. `read_file` and `write_file` were removed intentionally: `bash` already handles bounded reads (`cat`/`head`/`sed -n`/`rg`, 12 KiB head+tail with spill files) and literal heredoc writes (`cat <<'EOF'`), while `edit_file` prevents triple-nested shell-quoting failures and symlink clobbering on 2B-4B models, and `ask_question` powers native Ghost confirmation chips and `decisions.jsonl` flywheel capture. Cloud harnesses (`agy`, `claude`, `codex`) keep their own tool sets unchanged.
3. **Zero held-out leakage**: Never train on any prompt in `heldout_eval.py` (50 cases) or `macos_eval.py` (15 cases); enforce 5-gram Jaccard `< 0.40` in `author_neon_dataset.py` and strict zero 5-gram overlap for `shard_mac_ecosystem.jsonl`.
4. **Assistant-turn-only loss masking**: Always mask system, user, and tool tokens to `-100` in `train.py` so the small model learns tool calls and crisp replies without memorizing prompts or tool outputs.
5. **Binary weights stay off git**: Never commit `.gguf`, `.litertlm`, `.safetensors`, `.tar.gz`, `data/`, `out/`, or `work/`.
6. **Frontier teacher only for synthetic data**: Always use the highest-quality frontier model (Neon `gemini-4-neon-xhigh`, or equivalent frontier reasoning model) to author synthetic training trajectories and rubrics; never downgrade data generation to smaller/cheaper models.
7. **Clean copy**: Zero em-dashes, praise sandwiches, or AI boilerplate in synthetic trajectories.
8. **Unified cross-OS `icloud` CLI grammar**: Active macOS evals (`macos_eval.py`), shard author (`author_mac_neon_shard.py`), and `raw_shards/shard_mac_ecosystem.jsonl` use the unified `icloud` CLI grammar (`list`, `search`, `show`, `add`, `edit`, `delete --yes`, `open <app>:<id>`, `messages chats|history|send --yes`, `doctor`, `auth status`, `--quiet` bare JSON) matching Linux `icloud-for-omarchy` byte-for-byte; zero retired `ghost-apple` commands or legacy verbs (`read`/`create`/`complete`/`uncomplete`/`today`).
9. **Mid-turn frontier offload (`ghost cloud`)**: Local E2B turns can offload non-private coding (`ghost cloud --cwd <repo> "<task>"`), complex reasoning, or polished artifact writing (`ghost cloud "<sanitized prompt>" --out <file>`) after stripping personal details into placeholders (`[Person]`, `[Amount]`). `ghost cloud` keeps its pre-flight guard high-precision (blocking only unambiguous secrets and explicit private stores, zero false-positive nagging on normal repos/prompts), and `tool_guard.py` / `tool_guard.rs` gate `--allow-sensitive` overrides behind `ask_question` + `plan_hash`. Future Neon flywheel shards should reinforce placeholder anonymization before `ghost cloud` and clean recovery on sensitive-guard blocks.
10. **Colab Ultra default, explicit paid-VM opt-in**: Weekly pipelines and manual GGUF retrains default strictly to Colab Ultra (`run_colab_l4.sh`, `--auth=adc`). Paid Postpay Compute Engine runners (`run_gcp_l4.sh`, `run_gcp_litert_e2b_spike.sh`, and `--backend gcp`) refuse to create VMs unless `ALLOW_PAID_GCP_VM=1` is explicitly passed (Compute Engine is not covered by Google Cloud hard spend caps; `RESUME_VM=...` still works for rejoin/cleanup).

## Verification

```sh
python3 -m py_compile ./*.py flywheel/*.py tests/*.py
bash -n run_colab_l4.sh run_gcp_l4.sh run_gcp_litert_e2b_spike.sh flywheel/weekly_pipeline.sh
python3 author_mac_neon_shard.py validate
python3 author_neon_dataset.py build --dry-run
python3 -m unittest discover -s tests -v
```
