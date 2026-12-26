# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolated runner for one mini-swe-agent or tau task, invoked by evaluate.py."""

import json
import sys
from pathlib import Path


def mini(job, out, model, kwargs):
    import yaml
    from minisweagent import __version__, package_dir
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.docker import DockerEnvironment
    from minisweagent.models.litellm_model import LitellmModel

    class Attached(DockerEnvironment):
        # The parent owns container lifecycle, including timeout and grading.
        def _start_container(self):
            self.container_id = job["container"]

        def cleanup(self):
            pass

    swe = job["kind"] == "swe"
    assert __version__ == ("2.1.0" if swe else "2.4.6")
    name = "benchmarks/swebench.yaml" if swe else "mini.yaml"
    cfg = yaml.safe_load((package_dir / "config" / name).read_text())
    cfg["model"].update(model_name=model, model_kwargs=kwargs, cost_tracking="ignore_errors")
    cfg["agent"].update(cost_limit=0, step_limit=250, output_path=out / "trajectory.json")
    if swe:
        cfg["agent"]["instance_template"] = cfg["agent"]["instance_template"].replace("/testbed", "/app")
    env = Attached(image=job["image"], cwd=job["cwd"], env=cfg.get("environment", {}).get("env", {}), timeout=180)
    agent = DefaultAgent(LitellmModel(**cfg["model"]), env, **cfg["agent"])
    if job.get("validate"):
        return {"agent": __version__, "cwd": env.config.cwd}
    return agent.run(task=job["prompt"])


def tau(job, out, model, kwargs):
    from tau2.data_model.simulation import TextRunConfig
    from tau2.evaluator import evaluator_nl_assertions as assertions
    from tau2.runner import get_tasks, run_domain

    # Keep even assertion grading on the same local endpoint.
    assertions.DEFAULT_LLM_NL_ASSERTIONS = model
    assertions.DEFAULT_LLM_NL_ASSERTIONS_ARGS = kwargs | {"temperature": 0.0}
    cfg = TextRunConfig(
        domain=job["domain"],
        task_ids=job["ids"],
        num_trials=1,
        seed=job["seed"],
        max_concurrency=1,
        max_steps=200,
        max_errors=10,
        save_to=str(out / "tau"),
        llm_agent=model,
        llm_user=model,
        llm_args_agent=kwargs,
        llm_args_user=kwargs | {"temperature": 0.0},
    )
    cfg.validate()
    ids = {t.id for t in get_tasks(task_set_name=cfg.domain, task_split_name="base", task_ids=cfg.task_ids)}
    assert ids == set(cfg.task_ids)
    if job.get("validate"):
        return {"count": len(ids)}
    (simulation,) = run_domain(cfg).simulations
    if simulation.reward_info is None or simulation.task_id != cfg.task_ids[0]:
        raise ValueError("Missing reward or unexpected task")
    return {"reward": simulation.reward_info.reward}


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    config = json.loads((folder / "request.json").read_text())
    options = dict(api_base=config["url"], temperature=1.0, top_p=0.95, max_tokens=65536, timeout=5400, num_retries=0)
    run = tau if config["kind"] == "tau" else mini
    result = run(config, folder, "openai/" + config["model"], options)
    (folder / "result.json").write_text(json.dumps(result))
