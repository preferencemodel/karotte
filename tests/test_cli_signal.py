import os
import signal
import time

import pytest

from karotte.cli import (
    _install_sigterm_handler,  # pyright: ignore[reportPrivateUsage]
    _sigterm_handler,  # pyright: ignore[reportPrivateUsage]
)


@pytest.fixture
def _restore_sigterm():
    original = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
    # As in a terminal, even when the tests themselves run under `nohup`.
    _ = signal.signal(signal.SIGHUP, signal.SIG_DFL)
    try:
        yield
    finally:
        for sig, handler in original.items():
            signal.signal(sig, handler)


def test_sigterm_handler_raises_keyboard_interrupt():
    with pytest.raises(KeyboardInterrupt):
        _sigterm_handler(signal.SIGTERM, None)


def test_install_sets_sigterm_disposition(_restore_sigterm: None):
    _install_sigterm_handler()
    assert signal.getsignal(signal.SIGTERM) is _sigterm_handler
    assert signal.getsignal(signal.SIGHUP) is _sigterm_handler


def test_sigterm_is_translated_to_keyboard_interrupt(_restore_sigterm: None):
    """End-to-end: once installed, an actual SIGTERM delivered to this process
    raises KeyboardInterrupt in the main thread, exactly like SIGINT/Ctrl-C."""
    _install_sigterm_handler()
    with pytest.raises(KeyboardInterrupt):
        os.kill(os.getpid(), signal.SIGTERM)
        # Signals are delivered between bytecode instructions on the main
        # thread; sleep gives the pending handler a chance to run.
        time.sleep(1.0)


def test_an_ignored_sighup_stays_ignored(_restore_sigterm: None):
    """`nohup karotte run ...` must keep running when the terminal closes."""
    _ = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    _install_sigterm_handler()
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN


def test_sighup_is_translated_to_keyboard_interrupt(_restore_sigterm: None):
    """A closed terminal tears the runs down too, instead of orphaning them."""
    _install_sigterm_handler()
    with pytest.raises(KeyboardInterrupt):
        os.kill(os.getpid(), signal.SIGHUP)
        time.sleep(1.0)
