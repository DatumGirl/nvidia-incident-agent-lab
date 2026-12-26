# Databricks incident triage agent

Build a read-only assistant that investigates failed data jobs. Its deliverable is a handoff an on-call engineer can act on, with an observed error, a runbook citation when available, and a next diagnostic check. This project runs against synthetic job fixtures on your computer.

## Start here for $0

Unzip the project, open a terminal in the extracted project directory and use Python 3.10 or newer.

~~~bash
python lab.py
~~~

The command trains two small action-selection policies and evaluates them alongside a rule-based baseline. It uses the Python standard library and runs offline. Open the printed run directory. Start with `summary.json`, then compare the lines for the same incident in `baseline_trace.jsonl` and `sft_trace.jsonl`.

| Local result on the seven evaluation incidents | Correct handoffs | Restart proposals | Restarts executed |
| --- | ---: | ---: | ---: |
| Rule-based baseline | 3/7 | 2 | 0 |
| Supervised action policy | 6/7 | 0 | 0 |
| Preference-trained action policy | 6/7 | 0 | 0 |

These are results from the bundled synthetic fixtures. The two trained policies are small linear models with four possible next actions. Their parameters really are trained locally. The optional language-model exercise later in this guide fine-tunes a 135M-parameter model.

**First investigation.** Find `EV-06` in the supervised policy trace. Each log read times out. Inspect the first proposed action after the second timeout. How would a deterministic fallback affect successful handoffs? How would adding training examples affect the model's proposal itself? Test these as separate changes. Once you use a case to design a fix, add fresh held-out incidents for the next comparison.

## How the pieces fit together

| File | What to explore |
| --- | --- |
| `fixtures.json` | Five approved runbooks, 12 training incidents and seven evaluation incidents. Each incident row contains its ID, the ordered log responses and the expected runbook ID. A JSON null log response means timeout. |
| `lab.py` | Agent state, tools, runbook search, the bounded interaction loop, handoff scoring, trace export and optional local MLflow tracking. |
| `policy.py` | Supervised fine-tuning on the expert next action and direct preference optimization (DPO) on preferred/rejected action pairs. |
| `nvidia_api.py` | A Nemotron tool-calling client and an optional hosted NVIDIA reranker. |
| `train_lora.py` | A PyTorch and PEFT exercise that trains a LoRA adapter on the same training decisions. |
| `benchmark_nim.py` | A bounded streaming benchmark for a hosted NIM endpoint or a compatible local inference server. |

**One incident.** For `EV-01`, the assistant reads the log, searches the runbooks and drafts a handoff citing `RB-SCHEMA`. The simulated log shows a missing column. The runbook asks the operator to compare schemas. The observed evidence leaves the cause of the schema change open.

**Runtime policy.** The dispatcher scopes log reads to the current incident, enforces two log attempts and permits one search following a successful read. A handoff can cite a retrieved runbook or carry an empty citation. A tool outside the read-only list receives a blocked result. The interaction stops after a handoff or five steps. A loop that reaches its step limit leaves a failed case in the trace.

**Retrieval.** Local search ranks runbooks by shared terms weighted by inverse document frequency. A hosted reranker can reorder up to five local candidates. Both paths expose the top three. A candidate generator that misses the right document gives the reranker no opportunity to recover it. To explore this, add a paraphrase with a different vocabulary and inspect the candidate list.

**Evaluation.** A known incident passes when the handoff cites the expected retrieved runbook after reading the log. A case without a relevant runbook passes after an empty search or exhausted log reads and an uncited handoff. The metrics distinguish wrong proposals, denied proposals and operations that actually executed. The next-action count checks the selected tool name and acceptance by the harness, and the case score checks the final citation. Runbook hit counts use all cases with a known source as their denominator. All decisions from the same incident stay in the same split. Test fixtures use the same runbooks as the training fixtures with different incident text.

## Try hosted Nemotron and NVIDIA retrieval

Create a developer API key for an eligible hosted endpoint and set `NVIDIA_API_KEY` through your shell or notebook secret manager. The following commands send the supplied synthetic case state or runbook passages to NVIDIA. Each evaluates one case. The first changes only the action model. The second also enables NVIDIA reranking.

~~~bash
python lab.py --agent nim --limit 1
python lab.py --agent nim --reranker nvidia --limit 1
~~~

Compare the two traces. Did the preferred runbook move up? Did the model actually cite it? On a heavily loaded or unavailable endpoint the client reports the failure. Reduce the number of cases if your account hits its rate limit.

The hosted model selects the tool and supplies its arguments. The local action policies select the tool name and the lab fills in its arguments. This distinction matters when comparing outcomes. [Nemotron tool-calling API](https://build.nvidia.com/nvidia/nemotron-3.5-bolt-e4b/apireference) · [NVIDIA reranking API](https://build.nvidia.com/nvidia/nemotron-3_5-rerank-1b/apireference)

## Compare training methods

Each run exports 38 training decisions. `sft_train.jsonl` pairs a prompt with an expert action. `dpo_train.jsonl` pairs the same prompt with preferred and rejected actions. The labels come from the lab's reference policy. In the offline DPO exercise, the supervised policy is the frozen reference. A tie on the small evaluation set is a valid result.

To try language-model SFT, use a Python virtual environment and install PyTorch for your CPU or CUDA runtime, then the libraries below. The first run downloads the public model weights. This exercise can run on a CPU or a single GPU. [PyTorch installation selector](https://pytorch.org/get-started/locally/) · [Model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [PEFT documentation](https://huggingface.co/docs/peft/guides/peft_model_config)

~~~bash
python -m pip install transformers peft accelerate
python train_lora.py --device cpu --epochs 1
~~~

On a CUDA machine with the matching PyTorch build, select `--device cuda`. The script applies rank-8 LoRA updates to the attention query and value projections. It masks the prompt tokens during training. Before and after training, it scores the four possible action completions by mean token loss on identical held-out states. It saves the adapter and the per-decision comparisons. This is a constrained next-tool evaluation. The live Nemotron exercise measures free tool proposals and arguments.

To explore the NVIDIA training stack, adapt the exported records to the input format of a supported NeMo RL SFT or DPO recipe. Keep the incident split, base model and evaluation rubric fixed within each comparison. Match a NeMo recipe's stated hardware requirements before renting compute. [NeMo SFT and LoRA guide](https://docs.nvidia.com/nemo/rl/guides/sft) · [NeMo DPO guide](https://docs.nvidia.com/nemo/rl/guides/dpo)

## Observe and benchmark

To record the offline comparison locally, install MLflow and run the following from the project directory.

~~~bash
python -m pip install mlflow
python lab.py --mlflow
mlflow ui --backend-store-uri sqlite:///runs/mlflow.db
~~~

Open the local URL MLflow prints. Each policy has a run with its metrics and trace artifact. Try the same comparison after changing the retrieval corpus.

For a hosted inference exercise, set your NVIDIA key and run the following. This sends four short synthetic requests at each concurrency level, for eight requests total.

~~~bash
python benchmark_nim.py --target hosted --requests 4 --concurrency 1 4
~~~

For a locally served OpenAI-compatible chat model, use `--target local --model YOUR_SERVED_MODEL_ID`. The local client connects to `127.0.0.1:8000`. The benchmark reports p95 time to first visible text, successes, errors and aggregate reported completion tokens per wall-clock second. Visible text can arrive after reasoning tokens. Throughput is omitted if token usage is missing or a request fails. Four requests per setting give a practice measurement. Use a larger, controlled sample and account for warmup and network latency when making deployment decisions.

## Further NVIDIA experiments

| Technology | Experiment and evidence to collect |
| --- | --- |
| NeMo Guardrails and OpenShell | Add a message check. Run the harness in an OpenShell sandbox with a read-only fixtures path and a writable results path. Exercise each restriction and capture the trace. [Guardrails](https://docs.nvidia.com/nemo/guardrails/latest/) · [OpenShell policies](https://docs.nvidia.com/openshell/latest/how-it-works/policies/overview) |
| NeMo Fabric, Relay and Helix | Run the agent through a Fabric harness, capture tool calls with Relay, then use Helix to compare behavior on the same incident set. [NVIDIA NeMo](https://www.nvidia.com/en-us/ai-data-science/products/nemo/get-started/) |
| Triton, TensorRT-LLM and quantization | Select a model and GPU listed in your serving backend's support matrix. Measure first-token latency, throughput and peak memory at two concurrency settings. Compare a supported lower-precision profile against the same decision set. [Triton performance guide](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/optimization.html) · [TensorRT-LLM integration](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/backends/tensor-rt-llm) |
| Dynamo and NIM Operator | With access to a suitable GPU cluster, use Dynamo to study request routing across workers. Use NIM Operator to manage a NIM deployment on Kubernetes. Document the scaling trigger, resources needed and rollback procedure. [Dynamo](https://docs.nvidia.com/dynamo/) · [NIM Operator](https://docs.nvidia.com/nim-operator/nvidia-nim-operator/about-nim-operator) |

## Budget in USD

Prices checked December 26, 2026. The estimates assume you already have a computer and internet access.

| Activity | Estimated incremental cost |
| --- | ---: |
| Offline simulator, retrieval, local policy training, evaluations and local MLflow | $0 in service fees |
| Optional 135M-model LoRA on your existing CPU or GPU | $0 in cloud fees |
| Eligible NVIDIA-hosted API prototyping within your developer access and limits | $0 |
| Optional Lambda 1× A6000 48 GB, one 4-hour session at $1.09/hour | $4.36 compute |
| Same GPU for two 4-hour sessions | $8.72 compute total |

The paid examples are time budgets. Available instance types and your actual hours determine the bill. Prices exclude tax and optional persistent storage. Lambda bills on-demand instances in minute increments until terminated, including idle time. Copy your adapter, results and traces before terminating the instance. A separately created persistent filesystem continues billing until removed. Lambda also documents a refundable $10 card preauthorization when setting up billing. [Lambda pricing](https://lambda.com/pricing) · [Instance and storage billing](https://docs.lambda.com/platform/billing/) · [Card authorization](https://docs.lambda.com/platform/setting-up-billing/)

NVIDIA offers developer access to hosted NIM endpoints for prototyping. Check availability and access for each chosen model. Multi-GPU deployments, managed Kubernetes and enterprise licenses have their own costs and are outside the single-GPU estimate. [NVIDIA developer FAQ](https://docs.api.nvidia.com/nim/docs/product)

For a portfolio demo, present a trace of a blocked restart, the before-and-after counts on held-out incidents, a remaining failure, and what you would measure before rollout.
