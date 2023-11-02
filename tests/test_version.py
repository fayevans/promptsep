from __future__ import annotations

import promptsep


def test_version_is_string() -> None:
    assert isinstance(promptsep.__version__, str)
    assert promptsep.__version__.count(".") >= 2
