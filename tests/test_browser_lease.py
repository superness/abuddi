import asyncio
import browser_lease as bl


def test_acquire_release_single():
    async def go():
        assert await bl.acquire(9001, timeout=1) is True
        assert bl.is_held(9001) is True
        bl.release(9001)
        assert bl.is_held(9001) is False
    asyncio.run(go())


def test_second_acquirer_waits_until_release():
    async def go():
        assert await bl.acquire(9002, timeout=1) is True
        # second acquire times out while the lease is held
        assert await bl.acquire(9002, timeout=0.05) is False
        bl.release(9002)
        # now it can be taken
        assert await bl.acquire(9002, timeout=1) is True
        bl.release(9002)
    asyncio.run(go())


def test_queued_acquirer_gets_it_after_release():
    async def go():
        await bl.acquire(9003, timeout=1)
        order = []

        async def waiter():
            ok = await bl.acquire(9003, timeout=2)
            order.append(("acquired", ok))
            if ok:
                bl.release(9003)

        t = asyncio.create_task(waiter())
        await asyncio.sleep(0.1)
        order.append(("releasing",))
        bl.release(9003)
        await t
        assert order == [("releasing",), ("acquired", True)]
    asyncio.run(go())


def test_independent_ports_do_not_block():
    async def go():
        assert await bl.acquire(9004, timeout=1) is True
        assert await bl.acquire(9005, timeout=0.2) is True  # different port, not blocked
        bl.release(9004); bl.release(9005)
    asyncio.run(go())


def test_release_when_not_held_is_safe():
    bl.release(9099)  # must not raise
