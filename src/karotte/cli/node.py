def node() -> None:
    """Serve a node other than node 0 of a run on several nodes, until stopped."""
    from karotte.run_helpers import serve_node

    try:
        serve_node()
    except KeyboardInterrupt:
        pass
