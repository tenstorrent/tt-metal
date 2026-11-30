"""CPU test of ResidentStore.flush (pf2X 11-30 drain rule: P holds no gate / previous-run conversation when an AgentX window starts)."""
import numpy as np

from pf_two_node import p_prefix as PP


def test_flush_empties_idle_slots_keeps_busy_ones():
    st = PP.ResidentStore(4, 1 << 20, enabled=True)
    for i in range(4):
        st.slots[i] = object()
    st.busy.add(2)
    assert st.resident() == 4
    assert st.flush() == 3 and st.resident() == 1 and st.slots[2] is not None
    assert st.stats["flushed"] == 3
    assert st.flush() == 0
