"""Standalone CUDA LoRA training and intent scoring for the five-seed runs. Rules: ../RULES.md."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import itertools
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
from typing import Any

import numpy as np

DATASETS = {
    "banking77": ("PolyAI/banking77", "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6", "data", "label", 10003, 3080),
    "clinc150": ("clinc/clinc_oos", "155b9c710419136e17307b80d0a13e68cd46b4ec", "plus", "intent", 4500, 4500),
}
MODELS = {
    "qwen": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 32),
    "gemma": ("google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", 42),
}
SEEDS = (1, 2, 3, 4, 5)
LIMIT_SEEDS = (42, 7, 2026)
STAGES = ("train", "states", "head", "answer", "limit")
LR, RANK, ALPHA, LORA_LAYERS = 1e-5, 8, 160, 16
MAX_SEQUENCE, MAX_ANSWER, SCORE_BATCH = 2048, 48, 32
PACKAGES = ("torch", "transformers", "peft", "tokenizers", "accelerate", "huggingface-hub",
            "safetensors", "numpy", "pyarrow", "scikit-learn", "scipy", "threadpoolctl")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def locked(directory: Path) -> Any:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def atomic(path: Path) -> Any:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write(path: Path, value: dict) -> None:
    with atomic(path) as f:
        f.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def write_rows(path: Path, rows: list[dict]) -> None:
    with atomic(path) as f:
        for row in rows:
            f.write((json.dumps(row, allow_nan=False) + "\n").encode())


def example_row(text: str, intent: str) -> dict:
    return {"input": text, "output": json.dumps({"intent": intent})}


def parse_intent(text: str) -> str | None:
    try:
        obj = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("intent"), str):
        return obj["intent"]
    return None


def load_public(dataset: str) -> tuple[list[dict], list[dict]]:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    repo, revision, folder, column, n_train, n_test = DATASETS[dataset]
    local = Path(snapshot_download(repo, repo_type="dataset", revision=revision, token=False,
                                   allow_patterns=[f"{folder}/train-*.parquet", f"{folder}/test-*.parquet"]))
    paths = [sorted((local / folder).glob(f"{split}-*.parquet")) for split in ("train", "test")]
    schema = pq.read_schema(paths[0][0]).metadata
    names = json.loads(schema[b"huggingface"])["info"]["features"][column]["names"]
    train, test = ([example_row(row["text"], names[row[column]])
                    for path in files for row in pq.read_table(path).to_pylist()
                    if names[row[column]] != "oos"] for files in paths)
    if dataset == "clinc150":
        # Public recipe: seed 42, 20 shuffled train and 10 probe rows per intent.
        # The fixed CUDA design puts both sets in the 30% holdout pool.
        buckets: dict[str, list[dict]] = defaultdict(list)
        for row in train:
            buckets[json.loads(row["output"])["intent"]].append(row)
        rng = random.Random(42)
        picked, probe = [], []
        for intent in sorted(buckets):
            bucket = buckets[intent]
            rng.shuffle(bucket)
            picked.extend(bucket[:20])
            probe.extend(bucket[20:30])
        rng.shuffle(picked)
        train = probe + picked  # same row order as the public head
    n_labels = 77 if dataset == "banking77" else 150
    if (len(train), len(test)) != (n_train, n_test) or any(
        len({r["output"] for r in rows}) != n_labels for rows in (train, test)
    ):
        raise ValueError(f"Unexpected row or label count for {dataset}.")
    return train, test


def verified(directory: Path, seal: dict, split: str) -> list[dict]:
    path = directory / f"{split}.jsonl"
    entry = seal["files"][split]
    if sha(path) != entry["sha256"]:
        raise ValueError(f"Prepared {split} hash changed in {directory}.")
    rows = read_rows(path)
    if len(rows) != entry["rows"]:
        raise ValueError(f"Prepared {split} row count changed in {directory}.")
    return rows


def prepare(root: Path, dataset: str, fixture: bool) -> None:
    directory = root / dataset
    with locked(directory):
        seal_path = directory / "seal.json"
        repo, revision = ("synthetic", "1") if fixture else DATASETS[dataset][:2]
        source = {"dataset": dataset, "repo": repo, "revision": revision, "script_sha256": sha(Path(__file__))}
        if seal_path.exists():
            seal = read(seal_path)
            if seal["source"] != source:
                raise ValueError(f"Prepared source changed. Choose a new directory beside {directory}.")
            for split in ("train", "test"):
                verified(directory, seal, split)
            return
        if fixture:
            intents = ("balance", "transfer")
            train, test = ([example_row(f"{label} {split} {i}", label)
                            for label in intents for i in range(n)] for split, n in (("train", 10), ("test", 6)))
        else:
            train, test = load_public(dataset)
        files = {}
        for split, rows in (("train", train), ("test", test)):
            path = directory / f"{split}.jsonl"
            write_rows(path, rows)
            files[split] = {"rows": len(rows), "sha256": sha(path)}
        write(seal_path, {"source": source, "files": files})
        print(f"Prepared {dataset}: {len(train)} train, {len(test)} test", flush=True)


def split_training(rows: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    # Match split_rows for plain input/output pairs, including its first-occurrence order.
    unique = {(r["input"], r["output"]): r for r in reversed(rows)}
    shuffled = list(reversed(list(unique.values())))
    random.Random(seed).shuffle(shuffled)
    held = max(1, round(len(shuffled) * 0.30))
    return shuffled[held:], shuffled[:held]


def smoke_rows(rows: list[dict], labels: list[str], count: int) -> list[dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[row["output"]].append(row)
    quotas, remainder = divmod(count, len(labels))
    picked = [row for i, label in enumerate(labels) for row in buckets[label][:quotas + (i < remainder)]]
    if len(picked) != count:
        raise ValueError("Smoke selection cannot supply the requested rows per label.")
    return picked


def load(base: str, fixture: bool) -> tuple[Any, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if fixture:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        vocab = {w: i for i, w in enumerate(("[UNK]", "[EOS]", "user", "assistant", "balance", "transfer",
                                              "train", "test", "{", "}", '"', "intent", ":"))}
        backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        fixture_tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]",
                                              pad_token="[EOS]", padding_side="left")
        fixture_tok.chat_template = ("{% for m in messages %}{{ m.role + ' ' + m.content + ' ' }}{% endfor %}"
                                     "{% if add_generation_prompt %}assistant {% else %}[EOS]{% endif %}")
        torch.manual_seed(42)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                            eos_token_id=1, pad_token_id=1))
        return model, fixture_tok
    name, revision, depth = MODELS[base]
    opts = {"revision": revision, "token": False, "trust_remote_code": False}
    config = AutoConfig.from_pretrained(name, **opts)
    if getattr(config, "_commit_hash", None) != revision:
        raise ValueError("Downloaded model revision could not be verified.")
    tok = AutoTokenizer.from_pretrained(name, padding_side="left", **opts)
    factory: Any = AutoModelForCausalLM
    # The public checkpoints store text weights below the multimodal language_model prefix.
    model, info = factory.from_pretrained(name, config=config.get_text_config(), dtype=torch.bfloat16,
                                          key_mapping={r"^model\.language_model\.": "model."},
                                          attn_implementation="sdpa", output_loading_info=True, **opts)
    if info["missing_keys"] or info["mismatched_keys"] or len(model.model.layers) != depth:
        raise ValueError(f"Text model did not load completely: {info['missing_keys']}, {info['mismatched_keys']}.")
    return model.to("cuda"), tok


def tokens(tok: Any, row: dict, full: bool = False, thinking: bool = False) -> list[int]:
    chat = [{"role": "user", "content": row["input"]}]
    if full:
        chat.append({"role": "assistant", "content": row["output"]})
    return list(tok.apply_chat_template(chat, tokenize=True, return_dict=False,
                                       add_generation_prompt=not full, enable_thinking=thinking))


def training_example(tok: Any, row: dict, base: str) -> tuple[list[int], int]:
    # MLX used Qwen's default open <think> prefix for training. The target closes it empty.
    prompt, full = tokens(tok, row, thinking=base == "qwen"), tokens(tok, row, full=True)
    if not len(prompt) < len(full) < MAX_SEQUENCE:
        raise ValueError("Training example has no completion or exceeds the 2048-token limit.")
    if full[:len(prompt)] != prompt and not tok.decode(full, clean_up_tokenization_spaces=False).startswith(
        tok.decode(prompt, clean_up_tokenization_spaces=False)
    ):
        raise ValueError("Training template does not extend the rendered prompt.")
    # Qwen merges the last prompt newline with the next one. MLX still masks len(prompt).
    return full + [0], len(prompt)  # MLX default_loss also scores the first zero pad target.


def targets(model: Any, fixture: bool) -> list[str]:
    import torch

    depth = len(model.model.layers)
    count = 1 if fixture else LORA_LAYERS
    prefixes = tuple(f"model.layers.{i}." for i in range(depth - count, depth))
    names = [n for n, m in model.named_modules() if n.startswith(prefixes)
             and isinstance(m, (torch.nn.Linear, torch.nn.Embedding))]
    if any(not any(n.startswith(p) for n in names) for p in prefixes):
        raise ValueError("A selected decoder block has no LoRA targets.")
    return names


def train(model: Any, tok: Any, rows: list[dict], directory: Path, spec: dict) -> tuple[Any, dict]:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    fixture, seed = spec["fixture"], spec["seed"]
    fit, valid = split_training(rows, seed)
    if not fit:
        raise ValueError("The holdout leaves no training rows.")
    fitting = [training_example(tok, r, spec["base"]) for r in fit]
    validation = [training_example(tok, r, spec["base"]) for r in valid]
    torch.manual_seed(seed)
    names = targets(model, fixture)
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0,
                                            target_modules=names, bias="none", task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    rng = np.random.RandomState(seed)
    if not fixture:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()

    def loss(example: tuple[list[int], int]) -> Any:
        ids, offset = example
        sequence = torch.tensor(ids, device=model.device)
        logits = model(input_ids=sequence[None, :-1], use_cache=False,
                       logits_to_keep=len(ids) - offset).logits
        return F.cross_entropy(logits[0].float(), sequence[offset:])

    losses: list[float] = []
    best: dict = {}
    best_epoch = 0
    for epoch in range(1, spec["epochs"] + 1):
        model.train()
        for step, i in enumerate(rng.permutation(len(fitting)), 1):
            value = loss(fitting[i])
            if not torch.isfinite(value):
                raise ValueError("Training loss is not finite.")
            value.backward()
            # MLX Adam defaults to no bias correction.
            with torch.no_grad():
                for p, (m, v) in zip(params, moments):
                    if p.grad is not None:
                        m.mul_(.9).add_(p.grad, alpha=.1)
                        v.mul_(.999).addcmul_(p.grad, p.grad, value=.001)
                        p.addcdiv_(m, v.sqrt().add_(1e-8), value=-LR)
            model.zero_grad(set_to_none=True)
            if step == 1 or step % 250 == 0:
                print(f"epoch {epoch} step {step}/{len(fit)} loss {value.item():.5f}", flush=True)
        model.eval()
        total, count = 0.0, 0
        with torch.inference_mode():
            for example in validation:
                weight = len(example[0]) - example[1]
                total += loss(example).item() * weight
                count += weight
        value = total / count
        if not math.isfinite(value):
            raise ValueError("Validation loss is not finite.")
        if not losses or value < min(losses):
            best_epoch = epoch
            weights = get_peft_model_state_dict(model, save_embedding_layers=False)
            best = {k: v.detach().to("cpu", copy=True) for k, v in weights.items()}
        losses.append(value)
        print(f"epoch {epoch} validation loss {value:.5f}", flush=True)

    peak = None if fixture else torch.cuda.max_memory_allocated()
    minutes = (time.monotonic() - start) / 60
    set_peft_model_state_dict(model, best)
    adapter = directory / "adapter"
    model.save_pretrained(adapter, save_embedding_layers=False)
    return model, {"fit_rows": len(fit), "validation_rows": len(valid), "steps": len(fit) * spec["epochs"],
                   "validation_loss_by_epoch": losses, "best_epoch": best_epoch, "rank": RANK, "alpha": ALPHA,
                   "scale": ALPHA / RANK,
                   "learning_rate": LR, "batch_size": 1, "targets": names, "training_minutes": minutes,
                   "peak_allocated_bytes": peak, "artifacts": {f"adapter/{p}": sha(adapter / p) for p in
                   ("adapter_model.safetensors", "adapter_config.json")}}


def batches(tok: Any, rows: list[dict], device: Any) -> Any:
    prompts = [tokens(tok, r) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    for start in range(0, len(rows), SCORE_BATCH):
        indices = order[start:start + SCORE_BATCH]
        batch = tok.pad({"input_ids": [prompts[i] for i in indices]}, padding=True,
                        return_attention_mask=True, return_tensors="pt").to(device)
        yield indices, batch


def states(model: Any, tok: Any, training: list[dict], test: list[dict], directory: Path) -> dict:
    import torch

    decoder = model.get_base_model().model
    layers = len(decoder.layers)
    captured: list[Any] = []

    def capture(_module: Any, _args: Any, output: Any) -> None:
        captured.append(output[:, -1].to(dtype=torch.float16, device="cpu").numpy())

    hook = decoder.layers[-1].register_forward_hook(capture)
    matrices = {}
    model.eval()
    try:
        with torch.inference_mode():
            for split, rows in (("train", training), ("test", test)):
                features = np.empty((len(rows), model.config.hidden_size), dtype=np.float16)
                for indices, batch in batches(tok, rows, model.device):
                    decoder(**batch, use_cache=False)
                    features[indices] = captured.pop()
                if not np.isfinite(features).all():
                    raise ValueError(f"{split} hidden states are not finite.")
                matrices[split] = features
    finally:
        hook.remove()
    path = directory / "features.npz"
    with atomic(path) as f:
        np.savez(f, train=matrices["train"], test=matrices["test"])
    return {"layer": layers, "position": "prompt_last_pre_norm", "artifacts": {path.name: sha(path)}}


def head(training: list[dict], test: list[dict], directory: Path) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    with np.load(directory / "features.npz", allow_pickle=False) as data:
        train_x, test_x = data["train"].astype(np.float32), data["test"].astype(np.float32)
    train_y, test_y = (np.array([parse_intent(r["output"]) for r in rows]) for rows in (training, test))
    scaler = StandardScaler().fit(train_x)
    X = scaler.transform(train_x)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, train_y))
    best_c, best_cv = 0.01, -1.0
    with threadpool_limits(limits=4, user_api="blas"):
        for C in (0.01, 0.03, 0.1, 0.3, 1.0):
            cv = statistics.mean(LogisticRegression(C=C, max_iter=3000).fit(X[tr], train_y[tr])
                                 .score(X[va], train_y[va]) for tr, va in folds)
            print(f"head C={C:g} CV accuracy {cv:.5f}", flush=True)
            if cv > best_cv:
                best_c, best_cv = C, cv
        clf = LogisticRegression(C=best_c, max_iter=3000).fit(X, train_y)
        proba = clf.predict_proba(scaler.transform(test_x))
    correct = clf.classes_[proba.argmax(1)] == test_y
    path = directory / "confidence.jsonl"
    write_rows(path, [{"confidence": float(p), "correct": int(ok)} for p, ok in zip(proba.max(1), correct)])
    return {"accuracy": float(correct.mean()), "C": best_c, "cv_accuracy": best_cv,
            "artifacts": {path.name: sha(path)}}


def answer(model: Any, tok: Any, test: list[dict], fixture: bool) -> dict:
    import torch

    model.eval()
    correct, valid, done = 0, 0, 0
    stop = model.generation_config.eos_token_id
    stop_ids = [stop] if isinstance(stop, int) else list(stop or [])
    eos = sorted(set(stop_ids + [tok.eos_token_id]))
    with torch.inference_mode():
        for indices, batch in batches(tok, test, model.device):
            generated = model.generate(**batch, max_new_tokens=6 if fixture else MAX_ANSWER, use_cache=True,
                                       do_sample=False, temperature=None, top_p=None, top_k=None,
                                       eos_token_id=eos, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(generated[:, batch.input_ids.shape[1]:], skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
            for i, text in zip(indices, texts):
                label = parse_intent(text)
                correct += label is not None and label == parse_intent(test[i]["output"])
                valid += label is not None
            done += len(indices)
            if done % (8 * SCORE_BATCH) == 0 or done == len(test):
                print(f"Generated {done}/{len(test)} test answers", flush=True)
    return {"accuracy": correct / len(test), "correct": correct, "format_valid": valid}


# SGR from the public intent benchmark's routing/sgr.py (Geifman and El-Yaniv, 2017).
def _log_binom_cdf(k: int, n: int, p: float) -> float:
    """log P[X <= k] for X ~ Bin(n, p), summed in log space (stable for n in the thousands)."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 0.0 if k >= n else -math.inf
    lp, lq, lgn = math.log(p), math.log1p(-p), math.lgamma(n + 1)
    terms = [lgn - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq for j in range(k + 1)]
    top = max(terms)
    return top + math.log(sum(math.exp(t - top) for t in terms))


def binomial_upper_bound(errors: int, n: int, delta: float) -> float:
    """B*(r, delta, S) of Lemma 3.1: the b solving eq. (4), sum_{j<=errors} C(n,j) b^j (1-b)^(n-j) = delta.

    The CDF falls monotonically in b, so bisect. This is also the exact one-sided
    Clopper-Pearson upper limit at level 1 - delta.
    """
    if n == 0 or errors >= n:
        return 1.0
    lo, hi, log_delta = 0.0, 1.0, math.log(delta)
    for _ in range(100):
        mid = (lo + hi) / 2
        if _log_binom_cdf(errors, n, mid) > log_delta:
            lo = mid
        else:
            hi = mid
    return hi


# Ten cuts at 10% coverage steps: the same number of tests as the paper's binary search on a
# ~1,000-row sample (ceil(log2 1027) = 11), so the same delta / k per cut, without the
# path dependence. Forty cuts was tried first and its delta / 40 per cut made every seed
# keep nothing: this adapter sits at the 5% edge, where the union-bound cost decides.
GRID_CUTS = 10


def sgr(confidence: np.ndarray, correct: np.ndarray, target_risk: float, delta: float) -> dict:
    """Algorithm 1. Theorem 3.2: with prob >= 1 - delta, risk among accepted <= the returned bound.

    Rows are sorted by confidence descending, so a cut at z accepts the top z rows. The paper
    sorts so that a passing bound sets z_max = z; with a descending sort the same step is
    z_min = z (accept more). Each of the k = ceil(log2 m) steps uses delta / k (union bound).
    """
    order = np.argsort(-confidence, kind="stable")
    conf, wrong = confidence[order], 1 - correct[order].astype(int)
    m = len(conf)
    # Grid scan instead of the paper's binary search (changed 2026-11-04 after the Banking77
    # robustness run). The binary search assumes risk is monotone in coverage; on real data it
    # is not, and the search walked past the feasible region on one seed in three and at two
    # of four calibration sizes while a neighbouring size kept 58%. A fixed grid of k cuts,
    # each tested at delta / k, keeps Theorem 3.2's union-bound argument exactly (k tests,
    # each valid with probability 1 - delta / k) and cannot miss a feasible cut on the grid.
    k = min(GRID_CUTS, m)
    cuts = sorted({max(1, round(m * i / k)) for i in range(1, k + 1)})
    k = len(cuts)
    best = {"theta": math.inf, "bound": 1.0, "accepted": 0, "errors": 0}  # accept nothing if no cut passes
    for z in cuts:
        theta = float(conf[z - 1])
        accepted = int(np.sum(conf >= theta))  # ties at theta are accepted, matching evaluate()
        errors = int(wrong[:accepted].sum())
        bound = binomial_upper_bound(errors, accepted, delta / k)  # eq. (4) at delta / k
        if bound < target_risk and accepted > best["accepted"]:
            best = {"theta": theta, "bound": bound, "accepted": accepted, "errors": errors}
    n_acc = best["accepted"]
    return {
        "theta": best["theta"],
        "risk_bound": best["bound"],
        "empirical_selective_risk": best["errors"] / n_acc if n_acc else 0.0,  # eq. (1), empirical
        "coverage": n_acc / m,
        "accepted": n_acc,
        "errors_accepted": best["errors"],
        "calibrate_rows": m,
        "steps": k,
    }


def _wilson(x: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = x / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def evaluate(confidence: np.ndarray, correct: np.ndarray, theta: float) -> dict:
    """Apply a frozen theta to untouched rows."""
    keep = confidence >= theta
    wrong = 1 - correct.astype(int)
    n, n_acc = len(confidence), int(keep.sum())
    err_acc, err_def = int(wrong[keep].sum()), int(wrong[~keep].sum())
    return {
        "evaluate_rows": n,
        "accepted": n_acc,
        "acceptance_rate": n_acc / n if n else 0.0,
        "acceptance_wilson95": _wilson(n_acc, n),
        "errors_accepted": err_acc,
        "error_rate_accepted": err_acc / n_acc if n_acc else None,
        "error_rate_accepted_cp95_upper": binomial_upper_bound(err_acc, n_acc, 0.05),
        "error_rate_deferred": err_def / (n - n_acc) if n - n_acc else None,
    }


def sgr_run(confidence: np.ndarray, correct: np.ndarray, target_risk: float, delta: float, seed: int) -> dict:
    idx = np.random.default_rng(seed).permutation(len(confidence))
    explore, calibrate, test = np.array_split(idx, 3)
    cal = sgr(confidence[calibrate], correct[calibrate], target_risk, delta)
    return {
        "target_risk": target_risk,
        "delta": delta,
        "seed": seed,
        "explore_rows": len(explore),
        "calibrate": cal,
        "evaluate": evaluate(confidence[test], correct[test], cal["theta"]),
    }


def limit(directory: Path) -> dict:
    rows = read_rows(directory / "confidence.jsonl")
    conf = np.array([r["confidence"] for r in rows])
    correct = np.array([r["correct"] for r in rows])
    splits = [sgr_run(conf, correct, 0.05, 0.05, seed) for seed in LIMIT_SEEDS]
    for split in splits:
        if math.isinf(split["calibrate"]["theta"]):
            split["calibrate"]["theta"] = None
    return {"splits": splits}


def saved(directory: Path, path: Path, spec: dict) -> dict:
    receipt = read(path)
    if receipt["spec"] != spec:
        raise ValueError(f"Run inputs changed. Choose a new --out directory for {directory.name}.")
    for name, digest in receipt.get("artifacts", {}).items():
        if sha(directory / name) != digest:
            raise ValueError(f"Artifact hash changed: {directory / name}.")
    return receipt


def run_case(args: argparse.Namespace, dataset: str, base: str, seed: int) -> dict:
    import torch

    data = args.data / dataset
    directory = args.out / f"{dataset}-{base}-{seed}"
    seal_path = data / "seal.json"
    seal = read(seal_path)
    script = sha(Path(__file__))
    repo, revision = ("synthetic", "1") if args.cpu_fixture else DATASETS[dataset][:2]
    if seal["source"] != {"dataset": dataset, "repo": repo, "revision": revision, "script_sha256": script}:
        raise ValueError(f"Prepare {dataset} with the same script and fixture setting.")
    model_id, model_revision, _ = MODELS[base]
    spec = {
        "dataset": dataset, "base": base, "seed": seed, "epochs": args.epochs,
        "model": "random-llama" if args.cpu_fixture else model_id,
        "model_revision": "random-seed-42" if args.cpu_fixture else model_revision,
        "fixture": args.cpu_fixture, "train_rows": args.train_rows, "test_rows": args.test_rows,
        "seal_sha256": sha(seal_path), "script_sha256": script,
        "device": "cpu" if args.cpu_fixture else torch.cuda.get_device_name(),
        "cuda": None if args.cpu_fixture else torch.version.cuda,
        "versions": {name: version(name) for name in PACKAGES},
    }
    with locked(directory):
        return run_locked(args.stage, data, seal, directory, spec)


def run_locked(stage: str, data: Path, seal: dict, directory: Path, spec: dict) -> dict:
    result_path = directory / "result.json"
    stop = STAGES.index(stage) + 1 if stage in STAGES else len(STAGES)
    training = verified(data, seal, "train")
    labels = []
    if spec["train_rows"] is not None:
        labels = sorted({r["output"] for r in training})[:min(spec["train_rows"] // 5, spec["test_rows"])]
        training = smoke_rows(training, labels, spec["train_rows"])

    model, tok = None, None
    test: list[dict] = []
    receipts: dict[str, dict] = {}
    for step in STAGES[:stop]:
        if step == "states":
            test = verified(data, seal, "test")
            if labels:
                test = smoke_rows(test, labels, spec["test_rows"])
        path = directory / f"{step}.json"
        if path.exists():
            receipts[step] = saved(directory, path, spec)
            print(f"Resume {directory.name}: {step} complete", flush=True)
            continue
        if stage not in ("all", step):
            raise ValueError(f"Run {step} before {stage}.")
        start = time.monotonic()
        if step in ("train", "states", "answer") and model is None:
            model, tok = load(spec["base"], spec["fixture"])
            if step != "train":
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, directory / "adapter", token=False)
        if step == "train":
            model, metrics = train(model, tok, training, directory, spec)
        elif step == "states":
            metrics = states(model, tok, training, test, directory)
        elif step == "head":
            metrics = head(training, test, directory)
        elif step == "answer":
            metrics = answer(model, tok, test, spec["fixture"])
        else:
            metrics = limit(directory)
        receipts[step] = {"spec": spec, "stage_minutes": (time.monotonic() - start) / 60, **metrics}
        write(path, receipts[step])

    if stop < len(STAGES):
        return receipts[STAGES[stop - 1]]
    if result_path.exists():
        return saved(directory, result_path, spec)
    result = {
        "spec": spec, "head_accuracy": receipts["head"]["accuracy"],
        "answer_accuracy": receipts["answer"]["accuracy"],
        "train_rows": len(training), "test_rows": len(test),
        "training_minutes": receipts["train"]["training_minutes"],
        "peak_allocated_bytes": receipts["train"]["peak_allocated_bytes"],
        **{step: {k: v for k, v in receipt.items() if k != "spec"} for step, receipt in receipts.items()},
    }
    write(result_path, result)
    print(f"Saved {result_path}", flush=True)
    return result


def spread(values: list[float | None]) -> dict:
    measured = [v for v in values if v is not None]
    if not measured:
        return {"n": 0, "mean": None, "low": None, "high": None}
    return {"n": len(measured), "mean": statistics.mean(measured), "low": min(measured), "high": max(measured)}


def summarize(results: list[dict]) -> dict:
    summary: dict[str, dict] = {}
    public = {"banking77": 0.936, "clinc150": 0.956}
    for dataset, base in itertools.product(DATASETS, MODELS):
        cell = [r for r in results if (r["spec"]["dataset"], r["spec"]["base"]) == (dataset, base)]
        metrics = {k: spread([r[k] for r in cell]) for k in
                   ("head_accuracy", "answer_accuracy", "training_minutes", "peak_allocated_bytes")}
        metrics["limit"] = {str(seed): {k: spread([r["limit"]["splits"][i]["evaluate"][k] for r in cell])
                                       for k in ("acceptance_rate", "error_rate_accepted")}
                            for i, seed in enumerate(LIMIT_SEEDS)}
        gap = abs(metrics["head_accuracy"]["low"] - public[dataset])
        metrics["holds_across_seeds"] = round(gap, 12) <= 0.015
        summary[f"{dataset}-{base}"] = metrics
    for dataset in DATASETS:
        gemma, qwen = summary[f"{dataset}-gemma"], summary[f"{dataset}-qwen"]
        gap = abs(gemma["head_accuracy"]["mean"] - qwen["head_accuracy"]["mean"])
        gemma["holds_on_gemma"] = round(gap, 12) <= 0.02
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", *STAGES, "all"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--base", choices=MODELS)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--epochs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--train-rows", type=int, help="Smoke only. Pool size before the 30%% holdout.")
    parser.add_argument("--test-rows", type=int, help="Smoke only. Test rows to score.")
    parser.add_argument("--data", type=Path, default=Path("prepared"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--cpu-fixture", action="store_true")
    args = parser.parse_args()
    single = all(x is not None for x in (args.dataset, args.base, args.seed))
    if args.stage in STAGES and not single:
        parser.error("Pass --dataset, --base and --seed for a single stage.")
    if args.stage == "all" and not single and any(x is not None for x in (args.dataset, args.base, args.seed)):
        parser.error("Pass all three case selectors or omit them for the full grid.")
    if args.train_rows is not None or args.test_rows is not None:
        if not single or (args.train_rows or 0) < 10 or (args.test_rows or 0) < 6:
            parser.error("Pass a single case with at least 10 train rows and 6 test rows.")
    if args.stage == "all" and not single and not args.cpu_fixture and args.epochs != 2:
        parser.error("The full grid requires two epochs.")

    # Ignore implicit credentials, including credentials already present on the machine.
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    import torch

    if not args.cpu_fixture and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Pass --cpu-fixture only for the random offline fixture.")
    if not args.cpu_fixture and not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("The run requires native CUDA bf16.")
    torch.set_num_threads(2)
    datasets = [args.dataset] if args.dataset else (["banking77"] if args.cpu_fixture else list(DATASETS))
    bases = [args.base] if single else (["qwen"] if args.cpu_fixture else list(MODELS))
    seeds = [args.seed] if single else ([1] if args.cpu_fixture else list(SEEDS))

    if args.stage in ("prepare", "all"):
        for dataset in datasets:
            prepare(args.data, dataset, args.cpu_fixture)
    if args.stage == "prepare":
        return
    results = [run_case(args, dataset, base, seed) for dataset, base, seed in itertools.product(datasets, bases, seeds)]
    if len(results) == 20:
        with locked(args.out):
            write(args.out / "summary.json", summarize(results))
        print(f"Saved {args.out / 'summary.json'}", flush=True)
    elif args.stage != "all":
        print(json.dumps(results[0], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

