"""A real TLS handshake against the certificate configuration the server uses.

This is not a load test and does not touch a deployment: it proves that a
self-signed certificate wired through ``tls_configuration()`` is actually
accepted by uvicorn and that an HTTPS client can complete the handshake. The
deployment limitation (no load/proxy/expiry testing) remains.
"""

from __future__ import annotations

import datetime
import ipaddress
import socket
import threading
import time
import warnings
from pathlib import Path

import pytest

pytest.importorskip("cryptography")
pytest.importorskip("uvicorn")
httpx = pytest.importorskip("httpx")

import uvicorn  # noqa: E402
from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: E402
from cryptography.x509.oid import NameOID  # noqa: E402

import artificial_memory.api.server as server  # noqa: E402


def _write_self_signed(tmp_path: Path) -> tuple[Path, Path]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.datetime.now(datetime.UTC)
    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]
    )
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )

    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _plain_app(scope, receive, send) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/plain")],
        }
    )
    await send({"type": "http.response.body", "body": b"tls-ok"})


def test_tls_configuration_completes_a_real_handshake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cert_path, key_path = _write_self_signed(tmp_path)
    monkeypatch.setenv("LETHE_SSL_CERTFILE", str(cert_path))
    monkeypatch.setenv("LETHE_SSL_KEYFILE", str(key_path))

    tls = server.tls_configuration()
    assert tls == {
        "ssl_certfile": str(cert_path),
        "ssl_keyfile": str(key_path),
    }

    port = _free_port()
    config = uvicorn.Config(
        _plain_app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        lifespan="off",
        **tls,
    )
    running = uvicorn.Server(config)
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 15
        while not running.started and time.monotonic() < deadline:
            time.sleep(0.05)
        assert running.started, "uvicorn did not start with the TLS config"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            response = httpx.get(
                f"https://127.0.0.1:{port}/", verify=False, timeout=10
            )
        assert response.status_code == 200
        assert response.text == "tls-ok"
    finally:
        running.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()
