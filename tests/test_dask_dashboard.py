"""Compatibility of the locked Distributed dashboard dependencies."""

import asyncio

import pytest


def test_dashboard_cluster_closes_cleanly():
    """A running dashboard must close without synchronous-event-loop errors."""
    pytest.importorskip("bokeh")
    distributed = pytest.importorskip("distributed")

    async def exercise():
        async with distributed.LocalCluster(
            n_workers=0,
            processes=False,
            dashboard_address="127.0.0.1:0",
            asynchronous=True,
        ) as cluster:
            assert cluster.scheduler.services["dashboard"].port > 0

    asyncio.run(asyncio.wait_for(exercise(), timeout=15))
