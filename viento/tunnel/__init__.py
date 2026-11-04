"""
Viento Cloudflare Tunnel Package.

Provides managed Cloudflare Quick Tunnel (*.trycloudflare.com) subprocess supervision,
binary discovery, and terminal banners for one-command zero-config GPU sharing.
"""

from __future__ import annotations

from viento.tunnel.banner import print_serve_tunnel_banner, print_standalone_banner
from viento.tunnel.cloudflare import (
    TRYCLOUDFLARE_REGEX,
    CloudflareTunnel,
    TunnelInfo,
    download_cloudflared,
    ensure_cloudflared,
    find_cloudflared_binary,
    get_cloudflared_download_info,
)

__all__ = [
    "CloudflareTunnel",
    "TunnelInfo",
    "TRYCLOUDFLARE_REGEX",
    "ensure_cloudflared",
    "find_cloudflared_binary",
    "download_cloudflared",
    "get_cloudflared_download_info",
    "print_serve_tunnel_banner",
    "print_standalone_banner",
]
