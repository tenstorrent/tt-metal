# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``JobCallback``: a trainer callback that ``TrainingJob`` also tells about the failures the trainer can't."""

from __future__ import annotations

from typing import Any

from ttml.trainers import TrainerCallback


class JobCallback(TrainerCallback):
    """A ``TrainerCallback`` (all of the trainer's hooks) with the two hooks only ``TrainingJob`` fires:

    - ``on_setup_error(job, exception)``: ``setup`` failed: a config or a check, a plug-in, the device, the model.
      There may be no trainer yet.
    - ``on_train_error(trainer, exception)``: ``train`` raised, a callback's exception (a cancellation, say) included.
      The trainer's ``on_train_end`` doesn't fire.

    ``TrainingJob`` re-raises the exception after them. A plain ``TrainerCallback`` passed to it gets the trainer's
    hooks alone.
    """

    def on_setup_error(self, job: Any, exception: BaseException) -> None:
        pass

    def on_train_error(self, trainer: Any, exception: BaseException) -> None:
        pass
