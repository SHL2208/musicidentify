"""Công cụ CLI đánh giá độ chính xác pipeline Phân loại Song Type (0% Spotify API Quota).

Cách sử dụng:
  # Chỉ chạy Rule + Catalog (offline, <1s)
  python scripts/evaluate_song_type.py testcase3.xlsx --no-public-lookup --no-gemini

  # Chạy mẫu 300 bài với Deezer/iTunes + Gemini text-only
  python scripts/evaluate_song_type.py testcase3.xlsx --sample 300 --public-lookup --gemini
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

from backend.core.config import OUTPUT_DIR
from backend.core.container import get_container


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Đánh giá độ chính xác phân loại Song Type (Rule + Deezer/iTunes + Gemini)"
    )
    parser.add_argument("input_file", help="Đường dẫn file Excel/CSV (VD: testcase3.xlsx)")
    parser.add_argument("--sample", type=int, default=0, help="Giới hạn số bài lấy mẫu (0 = tất cả)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed khi lấy mẫu")
    parser.add_argument(
        "--public-lookup",
        dest="public_lookup",
        action="store_true",
        default=False,
        help="Bật Tầng 2: Tra cứu công khai Deezer + iTunes",
    )
    parser.add_argument(
        "--no-public-lookup",
        dest="public_lookup",
        action="store_false",
        help="Tắt Tầng 2 (chỉ chạy Rule/Catalog)",
    )
    parser.add_argument(
        "--gemini",
        dest="gemini",
        action="store_true",
        default=False,
        help="Bật Tầng 3: Gemini Text-Only theo lô 20 bài",
    )
    parser.add_argument(
        "--no-gemini",
        dest="gemini",
        action="store_false",
        help="Tắt Tầng 3 Gemini",
    )
    parser.add_argument("--workers", type=int, default=4, help="Số worker đa luồng cho Tầng 2")
    parser.add_argument("--no-cache", action="store_true", help="Bỏ qua cache kết quả SQLite")
    parser.add_argument("--no-export", action="store_true", help="Không xuất file Excel")
    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"❌ Không tìm thấy tệp: {input_path}")
        return 1

    container = get_container()
    parse_resp = container.song_type_controller.parse_batch_input(input_path)
    if not parse_resp.success or not parse_resp.data:
        print(f"❌ Lỗi đọc file: {parse_resp.message}")
        return 1

    items, orig_df = parse_resp.data
    if args.sample and args.sample > 0 and args.sample < len(items):
        import random

        rng = random.Random(args.seed)
        indices = sorted(rng.sample(range(len(items)), args.sample))
        items = [items[i] for i in indices]
        if orig_df is not None and len(orig_df) >= max(indices) + 1:
            orig_df = orig_df.iloc[indices].reset_index(drop=True)

    print(
        f"🚀 Bắt đầu đánh giá {len(items)} bài từ '{input_path.name}' "
        f"[public_lookup={args.public_lookup}, gemini={args.gemini}, workers={args.workers}]",
        flush=True,
    )
    t0 = time.time()
    last_log_t = [t0]
    last_phase = [""]

    def _on_progress(phase: str, done: int, total: int, _res) -> None:
        now = time.time()
        if phase != last_phase[0] or done == total or (now - last_log_t[0]) >= 5.0:
            last_phase[0] = phase
            last_log_t[0] = now
            pct = (done / total * 100) if total else 0.0
            print(
                f"   [{phase}] {done}/{total} ({pct:.1f}%) - {now - t0:.1f}s",
                flush=True,
            )

    results = container.song_type_service.classify_batch(
        items=items,
        use_public_lookup=args.public_lookup,
        use_gemini=args.gemini,
        max_workers=args.workers,
        on_progress=_on_progress,
        bypass_cache=args.no_cache,
    )
    elapsed = time.time() - t0
    print(f"⏱️ Hoàn tất trong {elapsed:.2f}s ({len(results)} kết quả)")

    evaluation = container.song_type_service.evaluate(results)
    if evaluation:
        acc = evaluation["accuracy"] * 100
        print(
            f"\n📊 ACCURACY: {acc:.2f}% ({evaluation['correct']}/{evaluation['total_evaluated']})"
        )
        print("-" * 72)
        print(f"{'Class':<12} {'Support':>8} {'TP':>6} {'FP':>6} {'FN':>6} {'Prec':>8} {'Recall':>8} {'F1':>8}")
        for lbl, m in evaluation["per_class"].items():
            print(
                f"{lbl:<12} {m['total']:>8} {m['tp']:>6} {m['fp']:>6} {m['fn']:>6} "
                f"{m['precision'] * 100:>7.1f}% {m['recall'] * 100:>7.1f}% {m['f1_score'] * 100:>7.1f}%"
            )
        print("-" * 72)
        print("Confusion Matrix (Row=GT, Col=Pred):")
        for gt_lbl, preds in evaluation["matrix"].items():
            row_str = "  ".join(f"{p}:{cnt}" for p, cnt in preds.items() if cnt > 0)
            print(f"  {gt_lbl:<10} -> {row_str}")
    else:
        print("ℹ️ File không có cột Ground Truth 'Song Type' để đối soát.")

    if not args.no_export:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = OUTPUT_DIR / f"song_type_eval_{input_path.stem}_{ts}.xlsx"
        excel_bytes = container.report_service.export_song_type_report(
            original_df=orig_df,
            results=results,
            evaluation=evaluation,
            format="xlsx",
        )
        out_path.write_bytes(excel_bytes)
        print(f"💾 Đã xuất báo cáo Excel: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
