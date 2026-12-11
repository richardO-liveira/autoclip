"""Security helpers for secret redaction, SSRF validation, subprocess env, and JSON safety."""

import ipaddress
import math
import os
from pathlib import Path
import re
import socket
from typing import Any, Dict, Mapping, Optional, Sequence, Union
import urllib.error
import urllib.request
from urllib.parse import urljoin, urlparse

SENSITIVE_SUBPROCESS_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def is_unc_path(raw: str) -> bool:
    """Return True if raw string or parsed Windows drive/anchor looks like a UNC/network path."""
    s = str(raw or "").strip()
    if len(s) >= 2 and s[0] in ("\\", "/") and s[1] in ("\\", "/"):
        return True
    try:
        p = Path(s)
        for part in (p.anchor, p.drive):
            if len(part) >= 2 and part[0] in ("\\", "/") and part[1] in ("\\", "/"):
                return True
    except Exception:
        return True
    return False


def sanitized_subprocess_env(base_env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Return a copy of the environment with sensitive API key variables stripped."""
    source = os.environ if base_env is None else base_env
    return {
        k: v
        for k, v in source.items()
        if k.upper() not in SENSITIVE_SUBPROCESS_ENV_VARS
    }


def sanitize_json_floats(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN, Inf, -Inf) with None for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_json_floats(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_floats(v) for v in value]
    return value


def allow_private_urls() -> bool:
    """Return True when AUTOCLIP_ALLOW_PRIVATE_URLS explicitly enables local/private URLs."""
    return os.environ.get("AUTOCLIP_ALLOW_PRIVATE_URLS", "").strip().lower() in ("1", "true", "yes")


def is_blocked_ip(ip_obj: Union[ipaddress.IPv4Address, ipaddress.IPv6Address]) -> bool:
    """Return True if the IP address is private, loopback, link-local, or otherwise non-global."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            return is_blocked_ip(ip_obj.ipv4_mapped)
        if ip_obj.sixtofour is not None:
            return is_blocked_ip(ip_obj.sixtofour)
        if ip_obj.teredo is not None:
            server_ip, client_ip = ip_obj.teredo
            if is_blocked_ip(server_ip) or is_blocked_ip(client_ip):
                return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevent urllib from automatically following HTTP 30x redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def _build_redirect_probe_headers(headers: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    clean_headers: Dict[str, str] = {}
    if headers:
        for k, v in headers.items():
            ks = str(k).replace("\r", "").replace("\n", "").strip()
            vs = str(v).replace("\r", "").replace("\n", "").strip()
            if ks and vs:
                clean_headers[ks] = vs
    if not any(k.lower() == "user-agent" for k in clean_headers):
        clean_headers["User-Agent"] = "Mozilla/5.0"
    return clean_headers


def _strip_sensitive_cross_origin_headers(headers: Dict[str, str]) -> None:
    for key in [k for k in headers if k.lower() in ("authorization", "cookie")]:
        headers.pop(key, None)


def revalidate_http_redirects(
    url: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    max_redirects: int = 5,
    timeout: float = 5.0,
) -> str:
    """Follow HTTP 30x redirects manually while validating each hop against SSRF rules."""
    current_url = validate_public_http_url(url, check_redirects=False)
    if allow_private_urls():
        return current_url

    opener = urllib.request.build_opener(_NoRedirectHandler())
    req_headers = _build_redirect_probe_headers(headers)

    for hop in range(max_redirects + 1):
        redirect_loc: Optional[str] = None
        fallback_to_get = False

        try:
            head_req = urllib.request.Request(current_url, headers=dict(req_headers), method="HEAD")
            with opener.open(head_req, timeout=timeout):
                return current_url
        except urllib.error.HTTPError as exc:
            try:
                if exc.code in (301, 302, 303, 307, 308):
                    redirect_loc = exc.headers.get("Location") if exc.headers else None
                    if not redirect_loc:
                        raise ValueError("URL bloqueada: redirecionamento HTTP sem destino.") from exc
                elif exc.code in (405, 501):
                    fallback_to_get = True
                else:
                    return current_url
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
        except (urllib.error.URLError, OSError, TimeoutError):
            fallback_to_get = True

        if fallback_to_get:
            get_headers = dict(req_headers)
            if not any(k.lower() == "range" for k in get_headers):
                get_headers["Range"] = "bytes=0-0"
            try:
                get_req = urllib.request.Request(current_url, headers=get_headers, method="GET")
                with opener.open(get_req, timeout=timeout):
                    return current_url
            except urllib.error.HTTPError as exc:
                try:
                    if exc.code in (301, 302, 303, 307, 308):
                        redirect_loc = exc.headers.get("Location") if exc.headers else None
                        if not redirect_loc:
                            raise ValueError("URL bloqueada: redirecionamento HTTP sem destino.") from exc
                    else:
                        return current_url
                finally:
                    try:
                        exc.close()
                    except Exception:
                        pass
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                raise ValueError(f"Não foi possível verificar redirecionamentos da URL: {exc}") from exc

        if redirect_loc is not None:
            if hop >= max_redirects:
                raise ValueError("URL bloqueada: número máximo de redirecionamentos excedido.")
            prev_host = (urlparse(current_url).hostname or "").strip().rstrip(".").lower()
            next_url = urljoin(current_url, str(redirect_loc).strip())
            current_url = validate_public_http_url(next_url, check_redirects=False)
            next_host = (urlparse(current_url).hostname or "").strip().rstrip(".").lower()
            if next_host != prev_host:
                _strip_sensitive_cross_origin_headers(req_headers)
            continue

        return current_url

    raise ValueError("URL bloqueada: número máximo de redirecionamentos excedido.")


def validate_public_http_url(
    raw_url: str,
    *,
    check_redirects: bool = False,
    headers: Optional[Mapping[str, str]] = None,
    max_redirects: int = 5,
    timeout: float = 5.0,
) -> str:
    """Validate that an HTTP/HTTPS URL resolves exclusively to public global IP addresses."""
    clean = str(raw_url or "").strip()
    parsed = urlparse(clean)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("Fonte inválida: informe um arquivo local válido ou URL HTTP/HTTPS.")
    try:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    except ValueError as exc:
        raise ValueError("Porta inválida na URL.") from exc

    raw_host = (parsed.hostname or "").strip()
    if not raw_host:
        raise ValueError("URL inválida: domínio ausente.")

    if allow_private_urls():
        return clean

    host_lower = raw_host.rstrip(".").lower()
    host_no_zone = host_lower.split("%", 1)[0].strip().rstrip(".")
    if (
        not host_no_zone
        or host_no_zone == "localhost"
        or host_no_zone == "localhost.localdomain"
        or host_no_zone.endswith((".localhost", ".local"))
    ):
        raise ValueError("URL bloqueada: endereços locais ou privados não são permitidos.")

    try:
        ip_literal = ipaddress.ip_address(host_no_zone)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if is_blocked_ip(ip_literal):
            raise ValueError("URL bloqueada: endereços IP privados, loopback ou reservados não são permitidos.")
    else:
        if "%" in raw_host:
            raise ValueError("URL bloqueada: endereços locais ou privados inválidos.")
        try:
            infos = socket.getaddrinfo(host_no_zone, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ValueError(f"Não foi possível resolver o domínio '{host_no_zone}'.") from exc
        if not infos:
            raise ValueError(f"Não foi possível resolver o domínio '{host_no_zone}'.")
        resolved_any = False
        for info in infos:
            addr = str(info[4][0]).split("%", 1)[0]
            try:
                ip_obj = ipaddress.ip_address(addr)
            except ValueError:
                continue
            resolved_any = True
            if is_blocked_ip(ip_obj):
                raise ValueError("URL bloqueada: destino resolve para endereços privados, loopback ou locais.")
        if not resolved_any:
            raise ValueError(f"Não foi possível resolver o domínio '{host_no_zone}'.")

    if check_redirects:
        return revalidate_http_redirects(
            clean,
            headers=headers,
            max_redirects=max_redirects,
            timeout=timeout,
        )
    return clean


def mask_secrets(
    text: Optional[str],
    extra_secrets: Optional[Sequence[str]] = None,
) -> str:
    """Mask API keys, credentials, and tokens in outputs and error logs."""
    if not text:
        return ""
    s = str(text)
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env_key = os.environ.get(env_name, "").strip()
        if env_key and len(env_key) >= 12 and env_key in s:
            s = s.replace(env_key, "[MASKED_API_KEY]")
    if extra_secrets:
        for secret in extra_secrets:
            sec = str(secret or "").strip()
            if sec and len(sec) >= 8 and sec in s:
                s = s.replace(sec, "[MASKED_API_KEY]")
    # Mask Google AI / Gemini API keys (AIza... and AQ.... tokens)
    s = re.sub(r"(AIza[0-9A-Za-z\-_]{35,})", r"[MASKED_API_KEY]", s)
    s = re.sub(r"(AQ\.[0-9A-Za-z\-_]{20,})", r"[MASKED_API_KEY]", s)
    # Mask embedded credentials in URLs (http, https, rtmp, rtmps, ftp, socks5, socks5h)
    s = re.sub(
        r"((?:https?|rtmps?|ftp|socks5h?)://)([^/\s:@]+):([^/\s@]+)@",
        r"\1[MASKED]:[MASKED]@",
        s,
        flags=re.IGNORECASE,
    )
    # Mask API key/token query parameters
    s = re.sub(
        r"((?:api[-_]?key|key|token|auth|secret)=)[^&\s'\"]+",
        r"\1[MASKED]",
        s,
        flags=re.IGNORECASE,
    )
    # Mask Bearer/Basic/Token/ApiKey/Api-Key auth tokens BEFORE generic header/JSON key-value pairs
    s = re.sub(
        r"(\b(?:Bearer|Basic|Token|Api-?Key)\s+)(?!\[MASKED\])[A-Za-z0-9_\-\.=+/]{8,}",
        r"\1[MASKED]",
        s,
        flags=re.IGNORECASE,
    )
    # Mask quoted Authorization / Proxy-Authorization / Cookie / Set-Cookie values
    s = re.sub(
        r"([\"']?(?:(?:proxy-)?authorization|(?:set-)?cookie)[\"']?[ \t]*:[ \t]*)([\"'])(?![ \t]*(?:Bearer|Basic|Token|Api-?Key|Digest)\s+\[MASKED\]\2)[^\r\n]*?\2",
        r"\1\2[MASKED]\2",
        s,
        flags=re.IGNORECASE,
    )
    # Mask unquoted Digest auth header values
    s = re.sub(
        r"(\bDigest\s+)(?!\[MASKED\])[^\r\n}]+",
        r"\1[MASKED]",
        s,
        flags=re.IGNORECASE,
    )
    # Mask unquoted Authorization / Proxy-Authorization / Cookie / Set-Cookie values
    s = re.sub(
        r"(\b(?:(?:proxy-)?authorization|(?:set-)?cookie)[ \t]*:[ \t]*)(?![ \t]*(?:Bearer|Basic|Token|Api-?Key|Digest)\s+\[MASKED\])(?![ \t]*\[MASKED\])(?![ \t]*[\"'])[^\r\n\"',}]+",
        r"\1[MASKED]",
        s,
        flags=re.IGNORECASE,
    )
    # Mask JSON/header key-value pairs (e.g. "api_key": "...", x-goog-api-key: ...)
    s = re.sub(
        r"([\"']?(?:x-goog-api-key|api[-_]?key|authorization|token|secret)[\"']?[ \t]*:[ \t]*[\"']?)(?![ \t]*(?:Bearer|Basic|Token|Api-?Key|Digest)\s+\[MASKED\])(?![ \t]*\[MASKED\])([^\"'\s,}]+)",
        r"\1[MASKED]",
        s,
        flags=re.IGNORECASE,
    )
    return s
