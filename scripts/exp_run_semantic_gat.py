import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

CONV_TYPES = ["gat", "gatv2", "transformer", "gated"]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def run_one(args, conv_type, out_dir, neighbor_hops=1):
    cmd = [
        sys.executable,
        "scripts/train_semantic_gat.py",
        "--data", args.data,
        "--device", args.device,
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--batch_size", str(args.batch_size),
        "--tau", str(args.tau),
        "--heads", str(args.heads),
        "--hidden_dim", str(args.hidden_dim),
        "--dropout", str(args.dropout),
        "--eval_interval", str(args.eval_interval),
        "--conv_type", conv_type,
        "--neighbor_hops", str(neighbor_hops),
    ]
    if args.self_loop:
        cmd.append("--self_loop")
    if args.no_residual:
        cmd.append("--no_residual")
    if args.no_eval:
        cmd.append("--no_eval")
    if getattr(args, "name_model", None):
        cmd.extend(["--name_model", args.name_model])
    if getattr(args, "name_language", None):
        cmd.extend(["--name_language", args.name_language])
    if getattr(args, "sup_only", False):
        cmd.append("--sup_only")
    if args.wd is not None:
        cmd.extend(["--wd", str(args.wd)])

    # GAU 门控相关参数（增量开关）
    if getattr(args, "use_gau_gate", False):
        cmd.append("--use_gau_gate")
        if getattr(args, "gate_hidden_dim", None) is not None:
            cmd.extend(["--gate_hidden_dim", str(args.gate_hidden_dim)])

    env = os.environ.copy()
    gau_suffix = "-gau" if getattr(args, "use_gau_gate", False) else ""
    tag = f"{conv_type}{gau_suffix}_hop{neighbor_hops}"
    log_fname = os.path.join(out_dir, f"{args.data}_{tag}_train.log")
    loss_fname = os.path.join(out_dir, f"{args.data}_{tag}_loss.jsonl")
    metrics_fname = os.path.join(out_dir, f"{args.data}_{tag}_metrics.jsonl")
    env["GAT_TRAIN_LOG"] = log_fname
    env["GAT_TRAIN_LOSS_JSONL"] = loss_fname
    env["GAT_TRAIN_METRICS_JSONL"] = metrics_fname

    print(f"[run] conv_type={conv_type} -> log={log_fname}")
    start = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dur = time.time() - start

    stdout = proc.stdout
    stderr = proc.stderr
    status = "ok" if proc.returncode == 0 else "fail"
    return {
        "conv_type": conv_type,
        "neighbor_hops": neighbor_hops,
        "use_gau_gate": getattr(args, "use_gau_gate", False),
        "gate_hidden_dim": getattr(args, "gate_hidden_dim", None),
        "cmd": " ".join(cmd),
        "status": status,
        "duration_sec": round(dur, 2),
        "returncode": proc.returncode,
        "stdout_tail": stdout.splitlines()[-5:],
        "stderr_tail": stderr.splitlines()[-5:],
        "loss_log": loss_fname,
        "metrics_log": metrics_fname,
        "raw_log": log_fname,
    }


def aggregate_results(results, out_file, args):
    payload = {
        "timestamp": datetime.now().isoformat(),
        "data": args.data,
        "device": args.device,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "tau": args.tau,
        "heads": args.heads,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "self_loop": args.self_loop,
        "no_residual": args.no_residual,
        "no_eval": args.no_eval,
        "eval_interval": args.eval_interval,
        "wd": args.wd,
        "neighbor_hops_list": getattr(args, "neighbor_hops_list", None),
        "runs": results,
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[done] aggregated results -> {out_file}")


def _load_jsonl(path):
    if not path or (not os.path.exists(path)):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def plot_curves(results, data, out_dir):
    if plt is None:
        print("[warn] matplotlib not available, skip plotting.")
        return
    # 去重：同一个 (conv_label, neighbor_hops) 只保留一个结果，优先保留 status=ok
    unique = {}
    for r in results:
        conv_label = f"{r.get('conv_type')}{'-gau' if r.get('use_gau_gate') else ''}"
        key = (conv_label, r.get("neighbor_hops", 1))
        prev = unique.get(key)
        if prev is None:
            unique[key] = r
        else:
            if prev.get("status") != "ok" and r.get("status") == "ok":
                unique[key] = r
    results_unique = list(unique.values())
    # Loss curves（所有唯一的 conv_type-hop），按 epoch 聚合，防止日志拼接导致首尾相连
    plt.figure()
    has_loss = False
    for r in results_unique:
        raw_loss_list = _load_jsonl(r.get("loss_log", ""))
        if not raw_loss_list:
            continue
        # 按 epoch 聚合（同一 epoch 多条记录时取平均）
        from collections import defaultdict

        loss_by_epoch = defaultdict(list)
        for x in raw_loss_list:
            e = x.get("epoch")
            v = x.get("loss")
            if e is None or v is None:
                continue
            loss_by_epoch[e].append(v)
        if not loss_by_epoch:
            continue
        has_loss = True
        epochs = sorted(loss_by_epoch.keys())
        vals = [sum(vs) / len(vs) for vs in (loss_by_epoch[e] for e in epochs)]
        conv_label = f"{r.get('conv_type')}{'-gau' if r.get('use_gau_gate') else ''}"
        label = f"{conv_label}-hop{r.get('neighbor_hops',1)}"
        plt.plot(epochs, vals, label=label)
    if has_loss:
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Loss Curves ({data})")
        plt.legend()
        plt.grid(True, alpha=0.3)
        loss_png = os.path.join(out_dir, f"{data}_gat_loss.png")
        plt.savefig(loss_png, dpi=150, bbox_inches="tight")
        print(f"[plot] saved {loss_png}")
    plt.close()

    # Eval metrics curves (dev set): MRR / Hits@1 / Hits@10 vs epoch（所有唯一的 conv_type-hop）
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    has_eval = False
    for r in results_unique:
        raw_metrics_list = _load_jsonl(r.get("metrics_log", ""))
        if not raw_metrics_list:
            continue
        # 按 epoch 聚合（同一 epoch 多条记录时取平均），避免重复写入导致折返锯齿
        from collections import defaultdict

        mrr_by_epoch = defaultdict(list)
        h1_by_epoch = defaultdict(list)
        h10_by_epoch = defaultdict(list)
        for x in raw_metrics_list:
            e = x.get("epoch")
            acc = x.get("acc", [None, None, None])
            mrr = x.get("mrr")
            if e is None or mrr is None or acc[0] is None or acc[2] is None:
                continue
            mrr_by_epoch[e].append(mrr)
            h1_by_epoch[e].append(acc[0])
            h10_by_epoch[e].append(acc[2])
        if not mrr_by_epoch:
            continue
        epochs = sorted(mrr_by_epoch.keys())
        mrrs = [sum(vs) / len(vs) for vs in (mrr_by_epoch[e] for e in epochs)]
        h1s = [sum(vs) / len(vs) for vs in (h1_by_epoch[e] for e in epochs)]
        h10s = [sum(vs) / len(vs) for vs in (h10_by_epoch[e] for e in epochs)]
        if any(v is None for v in mrrs) or any(v is None for v in h1s) or any(v is None for v in h10s):
            continue
        has_eval = True
        conv_label = f"{r.get('conv_type')}{'-gau' if r.get('use_gau_gate') else ''}"
        label = f"{conv_label}-hop{r.get('neighbor_hops',1)}"
        axes[0].plot(epochs, mrrs, label=label)
        axes[1].plot(epochs, h1s, label=label)
        axes[2].plot(epochs, h10s, label=label)

    if has_eval:
        axes[0].set_ylabel("MRR")
        axes[1].set_ylabel("Hits@1")
        axes[2].set_ylabel("Hits@10")
        axes[2].set_xlabel("Epoch")
        axes[0].set_title(f"Dev Metrics vs Epoch ({data})")
        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.legend()
        eval_png = os.path.join(out_dir, f"{data}_gat_eval_metrics.png")
        fig.tight_layout()
        fig.savefig(eval_png, dpi=150, bbox_inches="tight")
        print(f"[plot] saved {eval_png}")
    plt.close(fig)

    # Final bar chart for hits@1/5/10/MRR (last eval of each unique run)
    metrics_summary = []
    for r in results_unique:
        metrics_list = _load_jsonl(r.get("metrics_log", ""))
        if metrics_list:
            last = metrics_list[-1]
            metrics_summary.append({
                "conv_type": r["conv_type"],
                "neighbor_hops": r.get("neighbor_hops", 1),
                "use_gau_gate": r.get("use_gau_gate", False),
                "h1": last["acc"][0],
                "h5": last["acc"][1],
                "h10": last["acc"][2],
                "mrr": last["mrr"]
            })
    if metrics_summary:
        labels = []
        for m in metrics_summary:
            conv_label = f"{m['conv_type']}{'-gau' if m.get('use_gau_gate') else ''}"
            labels.append(f"{conv_label}-hop{m.get('neighbor_hops',1)}")
        x = range(len(labels))
        width = 0.2
        plt.figure(figsize=(8, 4))
        plt.bar([i - 1.5*width for i in x], [m["h1"] for m in metrics_summary], width, label="Hits@1")
        plt.bar([i - 0.5*width for i in x], [m["h5"] for m in metrics_summary], width, label="Hits@5")
        plt.bar([i + 0.5*width for i in x], [m["h10"] for m in metrics_summary], width, label="Hits@10")
        plt.bar([i + 1.5*width for i in x], [m["mrr"] for m in metrics_summary], width, label="MRR")
        plt.xticks(x, labels)
        plt.ylabel("Score")
        plt.title(f"Final Dev Metrics ({data})")
        plt.legend()
        plt.grid(True, axis="y", alpha=0.3)
        bar_png = os.path.join(out_dir, f"{data}_gat_eval_bar.png")
        plt.savefig(bar_png, dpi=150, bbox_inches="tight")
        print(f"[plot] saved {bar_png}")
        plt.close()

    # 针对单个 conv_type 的不同 hop 对比图（loss + dev metrics）
    from collections import defaultdict

    per_conv = defaultdict(list)
    for r in results_unique:
        conv_label = f"{r.get('conv_type')}{'-gau' if r.get('use_gau_gate') else ''}"
        per_conv[conv_label].append(r)

    for conv, runs in per_conv.items():
        # 如果该 conv_type 只有一个 hop，就不单独画对比图
        hops = sorted({r.get("neighbor_hops", 1) for r in runs})
        if len(hops) <= 1:
            continue

        # loss vs epoch（不同 hop）
        plt.figure()
        has_loss = False
        for r in sorted(runs, key=lambda x: x.get("neighbor_hops", 1)):
            raw_loss_list = _load_jsonl(r.get("loss_log", ""))
            if not raw_loss_list:
                continue
            from collections import defaultdict

            loss_by_epoch = defaultdict(list)
            for x in raw_loss_list:
                e = x.get("epoch")
                v = x.get("loss")
                if e is None or v is None:
                    continue
                loss_by_epoch[e].append(v)
            if not loss_by_epoch:
                continue
            has_loss = True
            epochs = sorted(loss_by_epoch.keys())
            vals = [sum(vs) / len(vs) for vs in (loss_by_epoch[e] for e in epochs)]
            hop = r.get("neighbor_hops", 1)
            label = f"hop{hop}"
            plt.plot(epochs, vals, label=label)
        if has_loss:
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title(f"Loss vs Epoch ({data}, conv={conv})")
            plt.legend()
            plt.grid(True, alpha=0.3)
            loss_png = os.path.join(out_dir, f"{data}_{conv}_hop_loss.png")
            plt.savefig(loss_png, dpi=150, bbox_inches="tight")
            print(f"[plot] saved {loss_png}")
        plt.close()

        # dev metrics vs epoch（不同 hop）
        fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
        has_eval = False
        for r in sorted(runs, key=lambda x: x.get("neighbor_hops", 1)):
            raw_metrics_list = _load_jsonl(r.get("metrics_log", ""))
            if not raw_metrics_list:
                continue
            from collections import defaultdict

            mrr_by_epoch = defaultdict(list)
            h1_by_epoch = defaultdict(list)
            h10_by_epoch = defaultdict(list)
            for x in raw_metrics_list:
                e = x.get("epoch")
                acc = x.get("acc", [None, None, None])
                mrr = x.get("mrr")
                if e is None or mrr is None or acc[0] is None or acc[2] is None:
                    continue
                mrr_by_epoch[e].append(mrr)
                h1_by_epoch[e].append(acc[0])
                h10_by_epoch[e].append(acc[2])
            if not mrr_by_epoch:
                continue
            epochs = sorted(mrr_by_epoch.keys())
            mrrs = [sum(vs) / len(vs) for vs in (mrr_by_epoch[e] for e in epochs)]
            h1s = [sum(vs) / len(vs) for vs in (h1_by_epoch[e] for e in epochs)]
            h10s = [sum(vs) / len(vs) for vs in (h10_by_epoch[e] for e in epochs)]
            if any(v is None for v in mrrs) or any(v is None for v in h1s) or any(v is None for v in h10s):
                continue
            has_eval = True
            hop = r.get("neighbor_hops", 1)
            label = f"hop{hop}"
            axes[0].plot(epochs, mrrs, label=label)
            axes[1].plot(epochs, h1s, label=label)
            axes[2].plot(epochs, h10s, label=label)

        if has_eval:
            axes[0].set_ylabel("MRR")
            axes[1].set_ylabel("Hits@1")
            axes[2].set_ylabel("Hits@10")
            axes[2].set_xlabel("Epoch")
            axes[0].set_title(f"Dev Metrics vs Epoch ({data}, conv={conv})")
            for ax in axes:
                ax.grid(True, alpha=0.3)
                ax.legend()
            eval_png = os.path.join(out_dir, f"{data}_{conv}_hop_eval_metrics.png")
            fig.tight_layout()
            fig.savefig(eval_png, dpi=150, bbox_inches="tight")
            print(f"[plot] saved {eval_png}")
        plt.close(fig)


def compute_hop_stats(triples_1, triples_2, pairs, max_hop=5):
    # undirected adjacency
    edges = set()
    for path in [triples_1, triples_2]:
        with open(path, "r", encoding="utf-8") as fr:
            for line in fr:
                if not line:
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                h, _, t = map(int, parts[:3])
                if h != t:
                    edges.add((h, t))
                    edges.add((t, h))
    from collections import defaultdict, deque
    adj = defaultdict(list)
    for h, t in edges:
        adj[h].append(t)
    stats = []
    for a, b in pairs:
        if a == b:
            stats.append(0)
            continue
        q = deque()
        q.append((a, 0))
        seen = {a}
        found = False
        while q:
            cur, d = q.popleft()
            if d >= max_hop:
                continue
            for nb in adj.get(cur, []):
                if nb == b:
                    stats.append(d + 1)
                    found = True
                    break
                if nb not in seen:
                    seen.add(nb)
                    q.append((nb, d + 1))
            if found:
                break
        if not found:
            stats.append(None)  # unreachable within max_hop
    finite = [x for x in stats if x is not None]
    summary = {
        "total": len(stats),
        "reachable": len(finite),
        "unreachable_within_max_hop": len(stats) - len(finite),
        "max_hop_limit": max_hop,
        "min": min(finite) if finite else None,
        "max": max(finite) if finite else None,
        "mean": float(sum(finite) / len(finite)) if finite else None,
        "median": float(sorted(finite)[len(finite)//2]) if finite else None,
        "hist": {k: finite.count(k) for k in range(1, max_hop+1)},
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run semantic GAT experiments over multiple conv_type and aggregate results.")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=50)
    # 与最优组合保持一致：lr=0.001, wd=0.0001, bs=1024
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--tau", type=float, default=0.07)
    # 与最优组合保持一致：heads=2, dropout=0.1
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--self_loop", action="store_true")
    parser.add_argument("--no_residual", action="store_true")
    parser.add_argument("--no_eval", action="store_true")
    # 默认 hop 数与最优组合一致：neighbor_hops=1
    parser.add_argument("--neighbor_hops", type=int, default=1, help="k-hop neighbors for graph construction (pass to train script)")
    parser.add_argument("--out_dir", type=str, default=None, help="Directory to store logs/results/plots")
    parser.add_argument(
        "--plot_only",
        nargs="?",
        const="",
        default=None,
        help="If set, skip runs and only plot using the given aggregated json; when path is omitted, use the latest run.",
    )
    parser.add_argument("--out", type=str, default=None, help="Aggregated result json file (default: <out_dir>/<data>_gat_multi_results.json)")
    parser.add_argument("--neighbor_hops_list", type=str, default=None, help="Comma-separated hops to sweep for a single conv (set --neighbor_sweep_conv)")
    parser.add_argument("--neighbor_sweep_conv", type=str, default=None, choices=CONV_TYPES, help="Conv type to sweep over neighbor_hops_list")
    parser.add_argument("--only_neighbor_sweep", action="store_true", help="If set, skip conv sweep and only run neighbor_hops_list for neighbor_sweep_conv")
    parser.add_argument("--hop_stats_max", type=int, default=5, help="Max hop for pair distance stats")
    parser.add_argument("--name_model", type=str, default=None,
                        help="语义 GAT 训练时使用的名称向量模型标签（与 process_name_embedding.py 的 --model 对齐），如 albert-base-v2。")
    parser.add_argument("--name_language", type=str, default="en",
                        help="语义 GAT 训练时使用的名称向量语言（与 process_name_embedding.py 的 --language 对齐），默认 en。")
    parser.add_argument("--sup_only", action="store_true", help="Use only sup_pairs (no expansion) when training semantic GAT.")
    parser.add_argument(
        "--use_gau_gate",
        action="store_true",
        help="Enable Qwen-style GAU gating in the underlying GraphEncoder for all runs in this sweep.",
    )
    parser.add_argument(
        "--gate_hidden_dim",
        type=int,
        default=None,
        help="Hidden dimension inside GAU gate (default: same as hidden_dim).",
    )
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = args.out_dir or os.path.join("exp_logs", "semantic_gat", args.data, timestamp)
    ensure_dir(base_dir)

    def _find_latest_result_file(data):
        base = os.path.join("exp_logs", "semantic_gat", data)
        if not os.path.isdir(base):
            return None
        candidates = []
        for name in os.listdir(base):
            p = os.path.join(base, name, f"{data}_gat_multi_results.json")
            if os.path.isfile(p):
                candidates.append((os.path.getmtime(p), p))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    if args.plot_only is not None:
        target_json = args.plot_only if args.plot_only else _find_latest_result_file(args.data)
        if not target_json:
            print("[error] plot_only specified but no result file found (provide path or run training first).")
            return
        with open(target_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
        results = payload.get("runs", [])
        plot_curves(results, args.data, os.path.dirname(target_json))
        print("Summary (plot-only):")
        for r in results:
            print(f"{r['conv_type']}: status={r.get('status')} log={r.get('raw_log')}")
        return

    out_file = args.out or os.path.join(base_dir, f"{args.data}_gat_multi_results.json")
    results = []
    # conv sweep（除非只做 hop sweep）
    if not args.only_neighbor_sweep:
        for conv in CONV_TYPES:
            res = run_one(args, conv, base_dir, neighbor_hops=1)
            results.append(res)
    # neighbor hops sweep for a specified conv
    if args.neighbor_sweep_conv and args.neighbor_hops_list:
        hops = [int(x) for x in args.neighbor_hops_list.split(",") if x.strip()]
        # 如果已经在 conv sweep 中跑过 hop=1，则在 hop sweep 阶段跳过 1，避免重跑
        if not args.only_neighbor_sweep:
            has_base = any(
                (r.get("conv_type") == args.neighbor_sweep_conv and r.get("neighbor_hops", 1) == 1)
                for r in results
            )
            if has_base:
                hops = [h for h in hops if h != 1]
        for h in hops:
            res = run_one(args, args.neighbor_sweep_conv, base_dir, neighbor_hops=h)
            results.append(res)

    # hop stats for pairs
    data_dir = os.path.join("data", args.data)
    sup_pairs_path = os.path.join(data_dir, "sup_pairs")
    ref_pairs_path = os.path.join(data_dir, "ref_pairs")
    triples_1 = os.path.join(data_dir, "triples_1")
    triples_2 = os.path.join(data_dir, "triples_2")
    def _load_pairs(path):
        arr = []
        with open(path, "r", encoding="utf-8") as fr:
            for line in fr:
                if not line:
                    continue
                parts = line.strip().split("\t")
                if len(parts) != 2:
                    continue
                arr.append((int(parts[0]), int(parts[1])))
        return arr
    train_pairs = _load_pairs(sup_pairs_path)
    dev_pairs = _load_pairs(ref_pairs_path)
    stats_train = compute_hop_stats(triples_1, triples_2, train_pairs, max_hop=args.hop_stats_max)
    stats_dev = compute_hop_stats(triples_1, triples_2, dev_pairs, max_hop=args.hop_stats_max)
    stats_path = os.path.join(base_dir, f"{args.data}_hop_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump({"train": stats_train, "dev": stats_dev}, f, ensure_ascii=False, indent=2)
    print(f"[stats] hop stats saved to {stats_path}")

    aggregate_results(results, out_file, args)
    plot_curves(results, args.data, base_dir)

    print("\nSummary:")
    for r in results:
        print(f"{r['conv_type']}: status={r['status']} dur={r['duration_sec']}s log={r['raw_log']}")


if __name__ == "__main__":
    main()

