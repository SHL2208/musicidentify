from unittest.mock import MagicMock, patch

from backend.services.r2_storage_service import R2StorageService


def test_r2_fallback_to_local_when_unconfigured(tmp_path, monkeypatch):
    for key in (
        "R2_ACCOUNT_ID",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET_NAME",
        "R2_PUBLIC_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    img = tmp_path / "track1.png"
    img.write_bytes(b"png-bytes")

    svc = R2StorageService()
    assert svc.client is None
    assert svc.upload_file(img, bucket="spectrograms") == str(img)


def test_r2_upload_success_with_prefix_and_content_type(tmp_path, monkeypatch):
    monkeypatch.setenv("R2_ACCOUNT_ID", "acc123")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "key123")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "sec123")
    monkeypatch.setenv("R2_BUCKET_NAME", "music-bucket")
    monkeypatch.setenv("R2_PUBLIC_BASE_URL", "https://pub-demo.r2.dev/")

    img = tmp_path / "abc_spec.png"
    img.write_bytes(b"fake-png")

    mock_client = MagicMock()
    with patch("boto3.client", return_value=mock_client) as mock_boto:
        svc = R2StorageService()
        url = svc.upload_file(img, bucket="spectrograms")

    mock_boto.assert_called_once_with(
        service_name="s3",
        endpoint_url="https://acc123.r2.cloudflarestorage.com",
        aws_access_key_id="key123",
        aws_secret_access_key="sec123",
        region_name="auto",
    )
    mock_client.put_object.assert_called_once()
    kwargs = mock_client.put_object.call_args.kwargs
    assert kwargs["Bucket"] == "music-bucket"
    assert kwargs["Key"] == "spectrograms/abc_spec.png"
    assert kwargs["ContentType"] == "image/png"
    assert url == "https://pub-demo.r2.dev/spectrograms/abc_spec.png"


def test_r2_upload_error_falls_back_to_local(tmp_path, monkeypatch):
    monkeypatch.setenv("R2_ACCOUNT_ID", "acc123")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "key123")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "sec123")
    monkeypatch.setenv("R2_BUCKET_NAME", "music-bucket")
    monkeypatch.setenv("R2_PUBLIC_BASE_URL", "https://pub-demo.r2.dev")

    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")

    mock_client = MagicMock()
    mock_client.put_object.side_effect = RuntimeError("network down")
    with patch("boto3.client", return_value=mock_client):
        svc = R2StorageService()
        res = svc.upload_file(audio, bucket="audio-samples")

    assert res == str(audio)
