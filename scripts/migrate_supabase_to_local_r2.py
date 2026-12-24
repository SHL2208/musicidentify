"""Script chuyển đổi dữ liệu (DB + Storage) từ Supabase sang PostgreSQL Local và Cloudflare R2."""

import argparse
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import boto3
import requests
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from sqlalchemy import create_engine, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.database import Base  # noqa: E402
from backend.core.models.db_models import (  # noqa: E402
    AcousticMetricsModel,
    AIArtistProjectModel,
    BenchmarkItemModel,
    BenchmarkRunModel,
    DetectionResultModel,
    DistributorCatalogModel,
    MediaAssetModel,
    SongTypeCatalogModel,
    TrackModel,
    VerifiedHumanArtistModel,
)

# Thứ tự bảng đảm bảo ràng buộc khóa ngoại (cha trước, con sau)
ORDERED_MODELS = [
    TrackModel,
    DetectionResultModel,
    AcousticMetricsModel,
    MediaAssetModel,
    DistributorCatalogModel,
    AIArtistProjectModel,
    VerifiedHumanArtistModel,
    SongTypeCatalogModel,
    BenchmarkRunModel,
    BenchmarkItemModel,
]

SERIAL_ID_TABLES = [
    "distributor_catalog",
    "ai_artist_projects",
    "verified_human_artists",
    "song_type_catalog",
]


def _normalize_pg_url(url: str) -> str:
    url = url.strip()
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


def _extract_object_key(url: str, default_prefix: str = "spectrograms") -> str:
    """Trích xuất '<bucket_or_prefix>/<filename>' từ Supabase public URL."""
    parsed_path = urlparse(url).path
    marker = "/storage/v1/object/public/"
    if marker in parsed_path:
        return parsed_path.split(marker, 1)[1].lstrip("/")
    return f"{default_prefix}/{Path(parsed_path).name}"


def _r2_object_exists(s3_client, bucket: str, key: str) -> bool:
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def migrate_database(source_url: str, target_url: str, dry_run: bool = False) -> None:
    """Sao chép toàn bộ 10 bảng từ Supabase sang PostgreSQL Local (idempotent)."""
    src_engine = create_engine(_normalize_pg_url(source_url))
    dst_engine = create_engine(_normalize_pg_url(target_url))

    if not dry_run:
        Base.metadata.create_all(bind=dst_engine, checkfirst=True)

    with Session(src_engine) as src_sess, Session(dst_engine) as dst_sess:
        for model in ORDERED_MODELS:
            table = model.__table__
            rows = src_sess.execute(select(model)).scalars().all()
            print(f"[DB] {table.name}: tìm thấy {len(rows)} bản ghi")
            if dry_run or not rows:
                continue

            col_names = [c.name for c in table.columns]
            payload = [{col: getattr(r, col) for col in col_names} for r in rows]
            stmt = pg_insert(table).values(payload).on_conflict_do_nothing()
            dst_sess.execute(stmt)

        if not dry_run:
            for tbl_name in SERIAL_ID_TABLES:
                dst_sess.execute(
                    text(
                        f"SELECT setval(pg_get_serial_sequence('{tbl_name}', 'id'), "
                        f"COALESCE(MAX(id), 1), MAX(id) IS NOT NULL) FROM {tbl_name}"
                    )
                )
            dst_sess.commit()
            print("[DB] Hoàn tất migrate và đồng bộ sequence ID.")


def migrate_storage(target_url: str, dry_run: bool = False) -> None:
    """Tải file từ URL Supabase cũ, đẩy lên Cloudflare R2 và cập nhật URL trong DB mới."""
    account_id = os.getenv("R2_ACCOUNT_ID", "").strip()
    access_key = os.getenv("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
    r2_bucket = os.getenv("R2_BUCKET_NAME", "").strip()
    r2_base_url = os.getenv("R2_PUBLIC_BASE_URL", "").strip().rstrip("/")

    if not all([account_id, access_key, secret_key, r2_bucket, r2_base_url]):
        raise RuntimeError(
            "Thiếu biến môi trường R2 (R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, "
            "R2_SECRET_ACCESS_KEY, R2_BUCKET_NAME, R2_PUBLIC_BASE_URL)."
        )

    if "r2.cloudflarestorage.com" in r2_base_url:
        raise RuntimeError(
            "R2_PUBLIC_BASE_URL đang trỏ tới S3 API endpoint (riêng tư). "
            "Hãy bật Public Access trong R2 Bucket Settings và dùng URL 'https://pub-xxxx.r2.dev' hoặc Custom Domain."
        )

    s3_client = boto3.client(
        service_name="s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
    )
    dst_engine = create_engine(_normalize_pg_url(target_url), pool_pre_ping=True)

    def _transfer_url(old_url: str, default_prefix: str) -> str | None:
        if not old_url or not old_url.startswith("http") or old_url.startswith(r2_base_url):
            return None
        object_key = _extract_object_key(old_url, default_prefix=default_prefix)
        new_url = f"{r2_base_url}/{object_key}"
        if dry_run:
            print(f"[R2 DRY-RUN] {old_url} -> {new_url}")
            return new_url

        if not _r2_object_exists(s3_client, r2_bucket, object_key):
            resp = requests.get(old_url, timeout=30)
            resp.raise_for_status()
            content_type = "image/png" if object_key.endswith(".png") else "audio/wav"
            s3_client.put_object(
                Bucket=r2_bucket,
                Key=object_key,
                Body=resp.content,
                ContentType=content_type,
            )
            print(f"[R2] Đã upload: {object_key}")
        else:
            print(f"[R2] Đã tồn tại, bỏ qua upload: {object_key}")
        return new_url

    # Đọc danh sách cần xử lý rồi đóng session ngay, tránh giữ kết nối DB mở suốt lúc upload HTTP
    with Session(dst_engine) as read_sess:
        asset_rows: list[tuple[str, str, str]] = [
            (str(a.id), str(a.asset_type), str(a.public_url or ""))
            for a in read_sess.execute(select(MediaAssetModel)).scalars().all()
        ]
        run_rows: list[tuple[str, str]] = [
            (str(r.id), str(r.confusion_matrix_image_url or ""))
            for r in read_sess.execute(select(BenchmarkRunModel)).scalars().all()
        ]

    asset_updates: list[dict[str, str]] = []
    for asset_id, asset_type, old_url in asset_rows:
        prefix = "audio-samples" if asset_type == "AUDIO_SAMPLE" else "spectrograms"
        try:
            new_url = _transfer_url(old_url, prefix)
            if new_url and not dry_run:
                asset_updates.append({"id": asset_id, "public_url": new_url})
        except Exception as exc:
            print(f"[R2 WARN] Lỗi migrate asset {asset_id}: {exc}")

    run_updates: list[dict[str, str]] = []
    for run_id, old_url in run_rows:
        try:
            new_url = _transfer_url(old_url, "spectrograms")
            if new_url and not dry_run:
                run_updates.append({"id": run_id, "confusion_matrix_image_url": new_url})
        except Exception as exc:
            print(f"[R2 WARN] Lỗi migrate benchmark run {run_id}: {exc}")

    if not dry_run and (asset_updates or run_updates):
        with Session(dst_engine) as write_sess:
            if asset_updates:
                write_sess.bulk_update_mappings(MediaAssetModel, asset_updates)  # type: ignore[arg-type]
            if run_updates:
                write_sess.bulk_update_mappings(BenchmarkRunModel, run_updates)  # type: ignore[arg-type]
            write_sess.commit()
        print(f"[R2] Đã cập nhật {len(asset_updates)} media_assets và {len(run_updates)} benchmark_runs.")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Migrate Supabase DB & Storage sang PostgreSQL Local + Cloudflare R2.")
    parser.add_argument("--source-db", default=os.getenv("SUPABASE_DATABASE_URL", ""), help="PostgreSQL URL của Supabase cũ")
    parser.add_argument("--target-db", default=os.getenv("DATABASE_URL", ""), help="PostgreSQL URL Local mới")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra, không ghi vào DB/R2")
    parser.add_argument("--skip-db", action="store_true", help="Bỏ qua bước migrate Database")
    parser.add_argument("--skip-storage", action="store_true", help="Bỏ qua bước migrate Storage lên R2")
    args = parser.parse_args()

    if not args.skip_db:
        if not args.source_db or not args.target_db:
            raise SystemExit("Cần cung cấp --source-db và --target-db (hoặc đặt trong .env).")
        migrate_database(args.source_db, args.target_db, dry_run=args.dry_run)

    if not args.skip_storage:
        if not args.target_db:
            raise SystemExit("Cần cung cấp --target-db để cập nhật URL sau khi upload lên R2.")
        migrate_storage(args.target_db, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
