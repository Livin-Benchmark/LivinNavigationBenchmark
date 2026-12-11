"""Shared WebSocket compatibility for evaluation clients."""
import inspect


def patch_websockets_proxy_compat():
    import websockets

    # Isaac Sim may load an older bundled websockets package that does not
    # accept the proxy kwarg used by LivinPolicyLab's websocket client.
    connect = websockets.connect
    if getattr(connect, "_livin_proxy_compat", False):
        return

    try:
        if "proxy" in inspect.signature(connect).parameters:
            return
    except (TypeError, ValueError):
        pass

    def connect_without_proxy(*args, proxy=None, **kwargs):
        _ = proxy
        return connect(*args, **kwargs)

    connect_without_proxy._livin_proxy_compat = True
    websockets.connect = connect_without_proxy
