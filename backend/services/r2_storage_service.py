import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class R2StorageService:
    """Dịch vụ tải tệp tin đa phương tiện lên Cloudflare R2 (S3-compatible Object Storage)."""

    def __init__(self):
        self.account_id = os.getenv("R2_ACCOUNT_ID", "").strip()
        self.access_key_id = os.getenv("R2_ACCESS_KEY_ID", "").strip()
        self.secret_access_key = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
        self.bucket_name = os.getenv("R2_BUCKET_NAME", "").strip()
        self.public_base_url = os.getenv("R2_PUBLIC_BASE_URL", "").strip().rstrip("/")
        self.client = None

        if (
            self.account_id
            and self.access_key_id
            and self.secret_access_key
            and self.bucket_name
            and self.public_base_url
        ):
            try:
                import boto3

                self.client = boto3.client(
                    service_name="s3",
                    endpoint_url=f"https://{self.account_id}.r2.cloudflarestorage.com",
                    aws_access_key_id=self.access_key_id,
                    aws_secret_access_key=self.secret_access_key,
                    region_name="auto",
                )
                logger.info("Khởi tạo kết nối Cloudflare R2 Storage thành công.")
            except Exception as e:
                logger.warning(f"Không thể khởi tạo Cloudflare R2 Client: {e}")

    def upload_file(self, local_path: Path | str, bucket: str = "spectrograms") -> str:
        """
        Tải file lên Cloudflare R2 dưới prefix `bucket` và trả về Public URL.
        Nếu tải lỗi hoặc chưa cấu hình, trả về đường dẫn file local an toàn.
        """
        path_obj = Path(local_path)
        if not path_obj.exists() or not self.client:
            return str(local_path)

        file_name = path_obj.name
        prefix = bucket.strip("/")
        object_key = f"{prefix}/{file_name}" if prefix else file_name
        content_type = "image/png" if file_name.endswith(".png") else "audio/wav"

        try:
            with open(path_obj, "rb") as f:
                self.client.put_object(
                    Bucket=self.bucket_name,
                    Key=object_key,
                    Body=f,
                    ContentType=content_type,
                )

            public_url = f"{self.public_base_url}/{object_key}"
            logger.info(
                f"Đã upload '{file_name}' lên Cloudflare R2 ({self.bucket_name}/{object_key}): {public_url}"
            )
            return public_url
        except Exception as e:
            logger.warning(
                f"Lỗi khi upload lên Cloudflare R2 ({file_name}): {e}. Dùng file local."
            )
            return str(local_path)
