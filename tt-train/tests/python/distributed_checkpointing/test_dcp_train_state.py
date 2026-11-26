# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The scheduler, dataloader and RNG block of a checkpoint, without a device.

Every generator comes back exactly; the ttml generator is restored only from this rank's own entry; scheduler and
dataloader state round-trip through header.json and must be JSON; what was asked for but not stored is named.
"""

import json
import os
import random
import sys
import warnings

import numpy as np
import pytest
import torch
import ttnn

from dcp_oracle import MISREAD_RNG, WRONG_LENGTH_RNG, Loader, advance_generators, host_draws, set_ttml_token

import ttml
from ttml.common.schedulers import CosineAnnealingScheduler, LinearScheduler, SequentialScheduler, StepScheduler
from ttml.distributed_checkpointing import _train_state
from ttml.distributed_checkpointing._errors import CheckpointError, IncompleteCheckpointError, VersionError
from ttml.distributed_checkpointing._index import read_header_json, write_header
from ttml.distributed_checkpointing._train_state import (
    TRAIN_STATE_KEY,
    capture_rng,
    capture_train_state,
    check_schedulers_agree,
    check_train_state,
    missing_train_state,
    passed_components,
    read_train_state,
    restore_rng,
    restore_train_state,
    this_position,
    warn_other_group_size,
    warn_unread_train_state,
)


def _adamw(lrs):
    """A device-free AdamW with one param group per LR and no parameters, as test_schedulers.py builds it."""
    cfg = ttml.optimizers.AdamWConfig.make(lr=lrs[0], beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0)
    groups = [{"params": [], "lr": lr} for lr in lrs[1:]]
    return ttml.optimizers.AdamW(ttml.NamedParameters(), cfg, param_groups=groups)


def test_every_generator_comes_back_exactly():
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.set_seed(11)
    random.seed(12)
    np.random.seed(13)
    torch.manual_seed(14)
    ttml.init.manual_seed(15)
    advance_generators()
    state = capture_rng(position=0)
    assert json.loads(json.dumps(state)) == state, "plain JSON, nothing numpy leaks into it"
    assert set(state) == {"format", "ranks"} and list(state["ranks"]) == ["0"]
    own = state["ranks"]["0"]
    assert set(own) == {"ttml", "python", "numpy", "ttml_init", "torch"}
    # Mid-stream, so the parts of each state that seeding leaves at their defaults must come back too.
    assert own["python"]["gauss_next"] is not None and own["numpy"]["has_gauss"] == 1 and own["numpy"]["pos"] != 624
    assert own["ttml_init"]["has_uint32"] == 1
    assert len(own["python"]["state"]) == 625 * 8 and len(own["numpy"]["state"]) == 624 * 8  # hex of u32
    expected = (host_draws(), ctx.get_generator_state())

    ctx.set_seed(99)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    ttml.init.manual_seed(0)
    assert ctx.get_generator_state() != own["ttml"]
    assert restore_rng(state, position=0) == ["rng.ttml", "rng.python", "rng.numpy", "rng.ttml_init", "rng.torch"]
    assert ctx.get_generator_state() == own["ttml"]
    # The same draws again, and the ttml generator reaches the same state through them (nothing drew from it).
    assert (host_draws(), ctx.get_generator_state()) == expected


def test_numpy_state_right_after_seeding_comes_back():
    """Right after ``np.random.seed`` numpy's position is 624, one past its last word, so the next draw regenerates the
    words. The position check takes 624."""
    np.random.seed(17)
    block = capture_rng(position=0)
    assert block["ranks"]["0"]["numpy"]["pos"] == 624
    expected = float(np.random.random())
    np.random.seed(18)
    assert "rng.numpy" in restore_rng(block, position=0)
    assert float(np.random.random()) == expected


def test_generator_without_stored_state_warns(monkeypatch):
    """A generator the checkpoint holds no state for keeps its state, with a warning."""
    block = capture_rng(position=0)
    without_numpy = json.loads(json.dumps(block))
    del without_numpy["ranks"]["0"]["numpy"]  # saved while numpy's global generator was not MT19937
    np.random.seed(7)
    numpy_before = np.random.get_state()[1].copy()
    with pytest.warns(UserWarning, match=r"no state for these generators, which keep their current state: \['numpy'\]"):
        restored = restore_rng(without_numpy, position=0)
    assert "rng.numpy" not in restored and np.array_equal(np.random.get_state()[1], numpy_before)

    monkeypatch.setitem(sys.modules, "torch", None)  # torch's state stored, torch not imported in this process
    with pytest.warns(UserWarning, match="holds torch's generator state, but torch is not imported: not restored"):
        restored = restore_rng(block, position=0)
    assert restored == ["rng.ttml", "rng.python", "rng.numpy", "rng.ttml_init"]


def test_capture_and_restore_default_to_this_process_position(monkeypatch, expect_error):
    """Without a position, both take this process's position in the group ``ranks=`` lists, as save and load number
    it: its rank in its current context with ranks=None (0 without a distributed context, here 3 under a faked one, so
    a default hard-coded to 0 fails), its index in a list (1 in [1, 3]). Never its MPI world rank, 7 here, which differs
    in a split launch. A list without this process is refused."""
    assert this_position() == 0 and list(capture_rng()["ranks"]) == ["0"]
    for name, value in (
        ("distributed_context_is_initialized", True),
        ("distributed_context_get_rank", 3),
        ("distributed_context_get_size", 5),
        ("distributed_context_world_rank", 7),
    ):
        monkeypatch.setattr(ttnn, name, lambda value=value: value, raising=False)
    assert this_position() == 3 and this_position([1, 3]) == 1
    state = capture_rng()
    assert list(state["ranks"]) == ["3"] and list(capture_rng(ranks=[1, 3])["ranks"]) == ["1"]
    assert restore_rng(state)[0] == "rng.ttml"
    with pytest.warns(UserWarning, match=r"no RNG state for position 3 \(it has positions \['0'\]\)"):
        assert restore_rng(capture_rng(position=0)) == []
    assert restore_rng(capture_rng(position=1), ranks=[1, 3])[0] == "rng.ttml"
    with expect_error(ValueError, r"rank 3 is not in ranks \[0, 1\]"):
        capture_rng(ranks=[0, 1])


def test_a_rank_restores_only_its_own_entry():
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.set_seed(5)
    random.seed(5)
    state = capture_rng(position=1)  # saved by the rank at position 1
    ctx.set_seed(6)
    random.seed(6)
    current = (ctx.get_generator_state(), random.getstate())
    with pytest.warns(UserWarning, match="no RNG state for position 0"):
        restored = restore_rng(state, position=0)
    assert restored == [] and (ctx.get_generator_state(), random.getstate()) == current
    assert restore_rng(state, position=1)[:2] == ["rng.ttml", "rng.python"]
    assert ctx.get_generator_state() == state["ranks"]["1"]["ttml"]


def test_scheduler_and_dataloader_round_trip_through_the_header(tmp_path):
    opt = _adamw([1e-3, 2e-3])
    sched = CosineAnnealingScheduler(opt, T_max=10)
    loader = Loader()
    for _ in range(3):
        sched.step()
        loader.advance()
    state = capture_train_state(scheduler=sched, dataloader=loader, rng=False)
    assert set(state) == {"scheduler", "dataloader"} and state["dataloader"] == {"position": 3}
    write_header(str(tmp_path), {"user": {"step": 3}, TRAIN_STATE_KEY: state})
    back = read_header_json(str(tmp_path))[TRAIN_STATE_KEY]
    assert back == state

    opt2 = _adamw([1e-3, 2e-3])
    sched2 = CosineAnnealingScheduler(opt2, T_max=10)
    loader2 = Loader()
    assert missing_train_state(back, scheduler=sched2, dataloader=loader2, rng=True) == ["train_state/rng"]
    assert restore_train_state(back, scheduler=sched2, dataloader=loader2, rng=True) == ["scheduler", "dataloader"]
    assert sched2.get_last_lrs() == sched.get_last_lrs() and opt2.get_group_lrs() == opt.get_group_lrs()
    sched.step()
    sched2.step()
    assert sched2.get_last_lrs() == sched.get_last_lrs()
    assert loader2.get_state_dict() == loader.get_state_dict()
    assert missing_train_state({}, scheduler=sched2) == ["train_state/scheduler"]
    assert restore_train_state({}, scheduler=sched2, dataloader=loader2, rng=True) == []


def test_a_header_without_a_train_state_object_is_refused(tmp_path, expect_error):
    ckpt = str(tmp_path / "step_0000001")
    os.makedirs(ckpt)
    envelope = {"format": "ttml-dcp", "version": 1, "user": {}}
    write_header(ckpt, {**envelope, TRAIN_STATE_KEY: {}})
    assert read_train_state(ckpt) == {}
    for header, found in ((envelope, "NoneType"), ({**envelope, TRAIN_STATE_KEY: ["rng"]}, "list")):
        write_header(ckpt, header)
        with expect_error(IncompleteCheckpointError, rf"has no train_state object \(found {found}\)"):
            read_train_state(ckpt)


@pytest.mark.parametrize("steps", [2, 7], ids=["mid_warmup", "into_cosine"])
def test_a_warmup_then_cosine_schedule_resumes_where_it_stopped(steps):
    """The common schedule: a linear warmup chained to a cosine decay, saved inside either child."""

    def schedule(opt):
        warmup = LinearScheduler(opt, start_factor=0.1, end_factor=1.0, total_steps=4)
        cosine = CosineAnnealingScheduler(opt, T_max=10)
        return SequentialScheduler(opt, [warmup, cosine], [4, 10])

    opt = _adamw([1e-3, 2e-3])
    sched = schedule(opt)
    for _ in range(steps):
        sched.step()
    stored = json.loads(json.dumps(capture_train_state(scheduler=sched, rng=False)))

    opt2 = _adamw([1e-3, 2e-3])
    sched2 = schedule(opt2)
    assert restore_train_state(stored, scheduler=sched2) == ["scheduler"]
    assert sched2.get_last_lrs() == sched.get_last_lrs() and opt2.get_group_lrs() == opt.get_group_lrs()
    for _ in range(6):  # across the milestone for the run saved mid-warmup
        sched.step()
        sched2.step()
        assert sched2.get_last_lrs() == sched.get_last_lrs()


def test_state_that_is_not_json_is_refused(expect_error):
    class _Bad:
        def get_state_dict(self):
            return {"position": np.int64(3)}

    with expect_error(CheckpointError, "dataloader state at /position: a int64 has no JSON form"):
        capture_train_state(dataloader=_Bad(), rng=False)


def _cosine_state() -> dict:
    sched = CosineAnnealingScheduler(_adamw([1e-3]), T_max=4)
    sched.step()
    return json.loads(json.dumps(sched.get_state_dict()))


def test_refused_state_stops_the_restore_first(expect_error):
    """A refused state stops the restore before anything else moves."""
    # A StepScheduler given a cosine scheduler's state: the run was configured differently.
    loader = Loader()
    stepper = StepScheduler(_adamw([1e-3]), step_size=2)
    before = stepper.get_state_dict()
    stored = {"scheduler": _cosine_state(), "dataloader": {"position": 5}}
    with expect_error(CheckpointError, r"the live scheduler refused the stored scheduler state \(KeyError"):
        restore_train_state(stored, scheduler=stepper, dataloader=loader)
    assert stepper.get_state_dict() == before, "a refusing scheduler keeps its state"
    assert loader.position == 0, "the scheduler is restored first, so the loader has not moved"


def test_a_group_of_another_size_is_warned_about_per_rank_state():
    """Per-rank state goes by position: a group of another size than the saving one restores each rank's state from
    the saving rank at its position, which ran another layout, and leaves the positions past its size unread. Rank 0
    says so once, suggesting rng=False when the generators are restored. Equal sizes, nothing stored per rank, or a
    load that restores neither (an evaluation) stay quiet."""
    stored = {
        "rng": {"format": 1, "ranks": {str(r): {} for r in range(5)}},
        "dataloader_ranks": {str(r): {"position": r} for r in range(5)},
    }
    with pytest.warns(UserWarning) as record:
        warn_other_group_size(stored, 5, 3, rng=True, dataloader=True)
    assert [str(w.message) for w in record] == [
        "the checkpoint was saved by 5 rank(s) and is loaded by 3: each rank restores the generators and dataloader "
        "state of the saving rank at its position, which ran another layout; the state stored for position(s) [3, 4] "
        "is not restored; pass rng=False to keep the current generators instead"
    ]
    with pytest.warns(UserWarning) as record:
        warn_other_group_size({"rng": {"format": 1, "ranks": {"0": {}, "1": {}}}}, 2, 4, rng=True, dataloader=True)
    assert [str(w.message) for w in record] == [
        "the checkpoint was saved by 2 rank(s) and is loaded by 4: each rank restores the generators of the saving "
        "rank at its position, which ran another layout; pass rng=False to keep the current generators instead"
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_other_group_size(stored, 5, 5, rng=True, dataloader=True)
        warn_other_group_size({"rng": stored["rng"], "dataloader": {"position": 1}}, 5, 3, rng=False, dataloader=True)
        warn_other_group_size({"scheduler": {"m_last_step": 3}}, 5, 3, rng=True, dataloader=True)
        warn_other_group_size(stored, 5, 3, rng=False, dataloader=False)  # an evaluation restores neither


def test_a_dataloader_stored_per_rank_restores_each_ranks_own(expect_error):
    """Dataloader states the saving ranks did not share are stored per rank, by position in the group: each rank
    restores the one at its position, and a rank the checkpoint holds none for is missing it, so a strict load refuses
    it rather than let its loader start over while the others resume."""
    stored = {"dataloader_ranks": {"0": {"position": 4}, "1": {"position": 5}}}
    for rank, position in ((0, 4), (1, 5)):
        loader = Loader()
        check_train_state(stored, dataloader=loader, rank=rank)
        assert missing_train_state(stored, dataloader=loader, rank=rank) == []
        assert restore_train_state(stored, dataloader=loader, rank=rank) == ["dataloader"]
        assert loader.position == position
    loader = Loader()
    assert missing_train_state(stored, dataloader=loader, rank=2) == ["train_state/dataloader"]
    assert restore_train_state(stored, dataloader=loader, rank=2) == [] and loader.position == 0
    with expect_error(TypeError, r"the dataloader passed \(list_iterator\) has no set_state_dict"):
        check_train_state(stored, dataloader=iter([]), rank=1)
    check_train_state(stored, dataloader=iter([]), rank=2)  # nothing stored for it: nothing to restore it with


def test_a_rank_that_leaves_state_another_rank_restores_unread_warns():
    """A rank that passes no scheduler or dataloader while another rank passes one warns when the checkpoint holds
    state for it, which goes unread. It stays quiet when no rank passes one (an evaluation load), when it passes one
    itself, and when the checkpoint holds nothing for it."""
    stored = {"scheduler": {"m_last_step": 3}, "dataloader_ranks": {"0": {"position": 4}, "1": {"position": 5}}}
    both = passed_components(scheduler=object(), dataloader=Loader())
    assert (both, passed_components(dataloader=Loader()), passed_components()) == (3, 2, 0)
    with pytest.warns(UserWarning) as record:
        warn_unread_train_state(stored, [both, 0], rank=1)
    assert [str(w.message) for w in record] == [
        f"rank(s) [0] of 2 restore a {name}, but rank 1 passes none: the {name} state the checkpoint holds for it is "
        "not restored"
        for name in ("scheduler", "dataloader")
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_unread_train_state(stored, [0, 0], rank=1)
        warn_unread_train_state(stored, [both, both], scheduler=object(), dataloader=Loader(), rank=1)
        warn_unread_train_state({"dataloader_ranks": {"0": {"position": 4}}}, [2, 0], rank=1)  # none stored for rank 1
        warn_unread_train_state({}, [both, 0], rank=1)


def test_a_strict_load_refuses_ranks_that_disagree_on_passing_a_scheduler(expect_error):
    """The checkpoint stores one scheduler state, which every rank restores: ranks that disagree on passing a scheduler
    are refused, from the flags every rank gathered, while ranks that disagree on a dataloader are not."""
    scheduler, loader = passed_components(scheduler=object()), passed_components(dataloader=Loader())
    both = passed_components(scheduler=object(), dataloader=Loader())
    for agreed in ([0, 0], [scheduler, both], [loader, 0]):
        check_schedulers_agree(agreed)
    with expect_error(
        CheckpointError,
        r"^rank\(s\) \[1, 2\] of 3 pass no scheduler while rank\(s\) \[0\] pass one; the checkpoint stores one "
        r"scheduler state, which every rank restores",
    ):
        check_schedulers_agree([both, loader, 0])


def test_component_without_state_setter_is_refused(expect_error):
    """A component that cannot take a state is refused before anything is placed."""
    stored = {"scheduler": {"m_last_step": 3}, "dataloader": {"position": 5}}
    with expect_error(TypeError, r"the dataloader passed \(list_iterator\) has no set_state_dict"):
        check_train_state(stored, dataloader=iter([]))
    check_train_state(stored, scheduler=StepScheduler(_adamw([1e-3]), step_size=2), dataloader=Loader())
    check_train_state({}, dataloader=iter([]))  # nothing stored for it: nothing to restore it with


_GENERATORS = ("ttml", "python", "numpy", "ttml.init", "torch")


def _live_generators() -> tuple:
    """Every generator's current state, in _GENERATORS order, comparable with ==."""
    numpy_state = np.random.get_state()
    return (
        ttml.autograd.AutoContext.get_instance().get_generator_state(),
        random.getstate(),
        (numpy_state[1].tobytes(),) + tuple(numpy_state[2:]),
        ttml.init.get_rng_state(),
        torch.get_rng_state().numpy().tobytes(),
    )


def _leave_the_stored_state() -> None:
    """Reseed and draw from every generator, so that none holds the state just captured: one set from its intact
    entry before a later entry is refused then differs from what it was."""
    ttml.autograd.AutoContext.get_instance().set_seed(7)
    advance_generators()


def _assert_unchanged(before: tuple) -> None:
    changed = [name for name, now, then in zip(_GENERATORS, _live_generators(), before) if now != then]
    assert not changed, f"set before the stored state was refused: {changed}"


def test_rng_state_is_checked_whole_before_any_generator_is_set(expect_error):
    block = capture_rng(position=0)
    _leave_the_stored_state()
    before = _live_generators()
    broken = json.loads(json.dumps(block))
    broken["ranks"]["0"]["numpy"]["state"] = "not hex"
    with expect_error(CheckpointError, "the stored RNG state is malformed"):
        check_train_state({"rng": broken}, rng=True, rank=0)
    with expect_error(CheckpointError, "the stored RNG state is malformed"):
        restore_rng(broken, position=0)
    _assert_unchanged(before)  # python's entry, decoded before numpy's, is intact
    newer = dict(block, format=2)
    with expect_error(VersionError, "newer than this reader"):
        check_train_state({"rng": newer}, rng=True, rank=0)
    # The whole train state passed where its RNG block belongs, and a block whose format is not a number, are refused.
    with expect_error(CheckpointError, r"not an RNG block \(found \['dataloader', 'rng'\]\)"):
        restore_rng({"dataloader": {"position": 1}, "rng": block}, position=0)
    with expect_error(CheckpointError, "RNG state format 'x' is not a version number"):
        restore_rng(dict(block, format="x"), position=0)
    check_train_state({"rng": block}, rng=False)  # not asked for: nothing to check


def test_rng_entries_keyed_by_anything_but_a_position_are_refused(expect_error):
    """The RNG block's entries are keyed by position, decimal digits. Any other key is refused by the check load runs
    before anything is placed, on every rank, whether or not the rank has an entry of its own; so is it by
    restore_rng."""
    block = capture_rng(position=0)
    for key in ("x", "²", "-1"):
        broken = {"format": 1, "ranks": {"0": block["ranks"]["0"], key: block["ranks"]["0"]}}
        message = rf"the RNG block's entries are keyed by position, a decimal number, not \['{key}'\]"
        for position in (0, 2):
            with expect_error(CheckpointError, message):
                check_train_state({"rng": broken}, rng=True, rank=position)
        with expect_error(CheckpointError, message):
            restore_rng(broken, position=2)


def test_each_rank_checks_its_own_stored_rng_entry(expect_error):
    """Every rank checks the RNG entry at its own position before anything is placed: a damaged entry of rank 1 stops
    rank 1, while rank 0, whose entry is intact, goes ahead."""
    block = capture_rng(position=0)
    block["ranks"]["1"] = json.loads(json.dumps(block["ranks"]["0"]))
    block["ranks"]["1"]["numpy"]["state"] = "not hex"
    check_train_state({"rng": block}, rng=True, rank=0)
    with expect_error(CheckpointError, "the stored RNG state is malformed"):
        check_train_state({"rng": block}, rng=True, rank=1)


@pytest.mark.parametrize("damage", list(WRONG_LENGTH_RNG.values()), ids=list(WRONG_LENGTH_RNG))
def test_rng_state_of_the_wrong_length_changes_no_generator(damage, expect_error):
    # Valid JSON and hex of the wrong length for its generator: refused while decoding, before any generator is set.
    block = capture_rng(position=0)
    _leave_the_stored_state()
    broken = json.loads(json.dumps(block))
    damage(broken["ranks"]["0"])
    before = _live_generators()
    with expect_error(CheckpointError, "the stored RNG state is malformed"):
        restore_rng(broken, position=0)
    _assert_unchanged(before)


@pytest.mark.parametrize("damage", list(MISREAD_RNG.values()), ids=list(MISREAD_RNG))
def test_misreadable_rng_state_is_refused(damage, expect_error):
    """RNG state a setter would misread is refused, and no generator changes."""
    block = capture_rng(position=0)
    _leave_the_stored_state()
    broken = json.loads(json.dumps(block))
    damage(broken["ranks"]["0"])
    before = _live_generators()
    with expect_error(CheckpointError, "the stored RNG state is malformed .*pass rng=False to load"):
        check_train_state({"rng": broken}, rng=True, rank=0)
    with expect_error(CheckpointError, "the stored RNG state is malformed"):
        restore_rng(broken, position=0)
    _assert_unchanged(before)
    check_train_state({"rng": broken}, rng=False)  # not asked for: not decoded, so a load without rng goes ahead


def test_the_ttml_text_must_have_the_form_this_build_writes(monkeypatch, expect_error):
    """libstdc++ writes an mt19937 as its 624 words and its position, libc++ as the 624 words alone, and each reads
    the other's text wrongly. The decoder expects the form the running build writes, so a build takes its own
    checkpoints and refuses the other's."""
    block = capture_rng(position=0)
    tokens = block["ranks"]["0"]["ttml"].split()
    this_form = len(tokens)
    assert this_form in (624, 625), f"an mt19937 text of {this_form} tokens"
    other_form = 624 if this_form == 625 else 625
    other = json.loads(json.dumps(block))
    other["ranks"]["0"]["ttml"] = " ".join(tokens[:624] + ["0"] * (other_form - 624))
    with expect_error(CheckpointError, f"has {other_form} tokens, not the {this_form} this build writes .*other C"):
        check_train_state({"rng": other}, rng=True, rank=0)
    # The right count, one bad token: the refusal names it, and says nothing of the other library.
    bad = json.loads(json.dumps(block))
    set_ttml_token(bad["ranks"]["0"], 5, "x")
    with expect_error(
        CheckpointError, r"token 5 of the ttml generator state, 'x', is not an ASCII decimal number"
    ) as e:
        check_train_state({"rng": bad}, rng=True, rank=0)
    assert "standard library" not in str(e.value)

    monkeypatch.setattr(_train_state, "_mt19937_text_tokens", lambda: other_form)  # a build with the other library
    check_train_state({"rng": other}, rng=True, rank=0)  # its own form decodes
    with expect_error(CheckpointError, f"has {this_form} tokens, not the {other_form} this build writes .*other C"):
        check_train_state({"rng": block}, rng=True, rank=0)


class _TupleLoader(Loader):
    """Stores a tuple, as random.Random().getstate() returns, and wants it back as one."""

    def get_state_dict(self) -> dict:
        return {"position": self.position, "shuffle": (1, 2)}

    def set_state_dict(self, state: dict) -> None:
        if not isinstance(state["shuffle"], tuple):
            raise TypeError("state vector must be a tuple")
        super().set_state_dict({"position": state["position"]})


def test_a_tuple_comes_back_as_a_list_and_the_refusal_says_so(expect_error):
    stored = capture_train_state(dataloader=_TupleLoader(), rng=False)
    assert stored["dataloader"]["shuffle"] == [1, 2], "JSON has no tuples"
    with expect_error(CheckpointError, r"does it take its state back as JSON types \(a tuple comes back as a list\)"):
        restore_train_state(stored, dataloader=_TupleLoader())


class _IntKeyScheduler:
    """A scheduler whose state keys its LRs by param group index, which JSON would hand back as strings."""

    def get_state_dict(self) -> dict:
        return {"group_lrs": {0: 1e-3}}


def test_state_that_would_not_read_back_as_written_is_refused(expect_error):
    # The scheduler's state goes through the same check as the dataloader's (test_state_that_is_not_json_is_refused).
    with expect_error(CheckpointError, "scheduler state at /group_lrs: key 0 is a int"):
        capture_train_state(scheduler=_IntKeyScheduler(), rng=False)
