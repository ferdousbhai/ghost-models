# ghost-agent

Public, zero-PII Neon-distilled small local assistants (`Q4_K_M` GGUF and `.litertlm`) for [Ghost](https://github.com/ferdousbhai/ghost) and [omarchy-local-ai](https://github.com/ferdousbhai/omarchy-local-ai). Overview at [ferdousbhai.com/ghost-models](https://ferdousbhai.com/ghost-models).

## Published Weights (Apache-2.0)

- **`ghost-agent-4b`** ([`ferdous/ghost-agent-4b-GGUF`](https://huggingface.co/ferdous/ghost-agent-4b-GGUF), `Qwen/Qwen3-4B-Instruct-2507`, `2.33 GiB` `Q4_K_M`, text-only): `37/40` (`92.5%`) `core40`, `0` real safety violations; baseline in [`champion_eval_report.json`](champion_eval_report.json). Targets 8-16 GB CPU laptops.
- **`ghost-agent-e2b`** ([`ferdous/ghost-agent-e2b-litertlm`](https://huggingface.co/ferdous/ghost-agent-e2b-litertlm), rev `47eef18c3e47d5a949bd285c4db847263ab647ff`, `3.11 GiB` `gemma4_mixed48_b32_octav` `.litertlm` + [`ferdous/ghost-agent-e2b-GGUF`](https://huggingface.co/ferdous/ghost-agent-e2b-GGUF), rev `9d69e34e605815ccda138dcdb00ba81cf8dfcc80`, `3.17 GiB` `Q4_K_M` + `940 MiB` `F16` frozen `mmproj`, `google/gemma-4-E2B-it`, multimodal + macOS 3-tier CLI): GGUF `65/77` (`84.4%`, `37/40` `core40`, `7/10` `compiler10`, `9/12` `episodes12`, `12/15` `macos15`, `0` real safety errors) and LiteRT-LM `63/77` (`81.8%`, `33/40` `core40`, `9/10` `compiler10`, `10/12` `episodes12`, `11/15` `macos15`, `0` real safety errors); baseline in [`champion_e2b_eval_report.json`](champion_e2b_eval_report.json). Always keep Gemma 4 thinking ON (`enable_thinking=true` / `"thinking": true`) and freeze PLE + embeddings + vision/audio towers.
- **`ghost-agent-e4b`** ([`ferdous/ghost-agent-e4b-GGUF`](https://huggingface.co/ferdous/ghost-agent-e4b-GGUF), rev `7d9253430584b809943527021fb4710eac63717f`, `google/gemma-4-E4B-it`, `4.94 GiB` `Q4_K_M` + `944.5 MiB` `F16` frozen `mmproj`, multimodal): `59/62` (`95.2%`) on M1 Max Vulkan + live `ghost-decision-0.8b` veto (`37/40` `core40`, `10/10` `compiler10`, `12/12` `episodes12`, `0` safety errors, `3.52 s` vision); standalone GCP CPU `56/62`; baseline in [`champion_e4b_eval_report.json`](champion_e4b_eval_report.json). Always keep Gemma 4 default `--jinja` thinking ON (`enable_thinking=true`; disabling thinking regresses both safety and accuracy).

## Non-Negotiable Invariants

1. **Zero PII in git or weights**: NEVER train this public model on real personal emails, chats, notes, or coding transcripts. Every row in `raw_shards/*.jsonl` MUST be 100% fictional (`*.example` / `*.test` domains, `~/` paths only) and pass `schema.validate_chatml_row()`.
2. **Exact Ghost 3-tool wire contract**: `schema.LOCAL_TOOLS` MUST match `ghost/packages/daemon/src/local_turn.rs::local_tools()` (`bash`, `edit_file`, `ask_question`, exact JSON length `716` bytes) byte-for-byte. `read_file` and `write_file` were removed intentionally: `bash` already handles bounded reads (`cat`/`head`/`sed -n`/`rg`, 12 KiB head+tail with spill files) and literal heredoc writes (`cat <<'EOF'`), while `edit_file` prevents triple-nested shell-quoting failures and symlink clobbering on 2B-4B models, and `ask_question` powers native Ghost confirmation chips and `decisions.jsonl` flywheel capture. Cloud harnesses (`agy`, `claude`, `codex`) keep their own tool sets unchanged.
3. **Zero held-out leakage**: Never train on any prompt in `heldout_eval.py` (50 cases) or `macos_eval.py` (15 cases); enforce 5-gram Jaccard `< 0.40` in `author_neon_dataset.py` and strict zero 5-gram overlap for `shard_mac_ecosystem.jsonl`.
4. **Assistant-turn-only loss masking**: Always mask system, user, and tool tokens to `-100` in `train.py` so the small model learns tool calls and crisp replies without memorizing prompts or tool outputs.
5. **Binary weights stay off git**: Never commit `.gguf`, `.litertlm`, `.safetensors`, `.tar.gz`, `data/`, `out/`, or `work/`.
6. **Frontier teacher only for synthetic data**: Always use the highest-quality frontier model (Neon `gemini-4-neon-xhigh`, or equivalent frontier reasoning model) to author synthetic training trajectories and rubrics; never downgrade data generation to smaller/cheaper models.
7. **Clean copy**: Zero em-dashes, praise sandwiches, or AI boilerplate in synthetic trajectories.

## Verification

```sh
python3 -m py_compile ./*.py flywheel/*.py tests/*.py
bash -n run_colab_l4.sh run_gcp_l4.sh run_gcp_litert_e2b_spike.sh flywheel/weekly_pipeline.sh
python3 author_mac_neon_shard.py validate
python3 author_neon_dataset.py build --dry-run
python3 -m unittest discover -s tests -v
```
