"""One prompt, four independently sampled completions, teacher-forced at the saved policy temperature."""
from dataclasses import dataclass
import numpy as np

MAX_NEW = 8192
MAX_PROMPT = 1024
VOCAB = 128256
GROUP = 4
TEMPERATURE = 1.0        # verl and prime-rl default
LENGTH_PENALTY = .1      # prime-rl 'linear' penalty on output tokens, weight from its IPO ablation


@dataclass
class Group:
    ids: np.ndarray
    targets: np.ndarray
    old: np.ndarray
    mask: np.ndarray
    advantage: np.ndarray

    @property
    def weights(self):
        """One weight per answer on every token; the update is divided by the request's trained tokens."""
        return self.mask * self.advantage[:, None]


def shaped_advantage(rewards, lengths):
    """prime-rl grpo.py: reward - pass_rate * weight * length / longest, minus the group mean; uniform groups do not train."""
    rewards, lengths = np.asarray(rewards, np.float64), np.asarray(lengths, np.float64)
    if (rewards == rewards[0]).all():
        return np.zeros(len(rewards))
    shaped = rewards - rewards.mean() * LENGTH_PENALTY * lengths / lengths.max()
    return shaped - shaped.mean()


def pack(prompt, completions, old, rewards, *, chunk=128, buckets=None):
    if not (1 <= len(prompt) <= MAX_PROMPT and chunk > 0 and chunk % 32 == 0):
        raise ValueError('Invalid prompt length or chunk size')
    if len(completions) != GROUP or len(old) != GROUP:
        raise ValueError('Expected four trajectories per prompt')
    rewards = np.asarray(rewards, np.float64)
    if rewards.shape != (GROUP,) or not np.isin(rewards, [0, 1]).all():
        raise ValueError('Expected four binary terminal rewards')
    adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
    lengths = [len(row) for row in completions]
    if min(lengths) < 1 or max(lengths) > MAX_NEW:
        raise ValueError('Generated length must be 1 to 8192 inclusive')
    start = len(prompt) - 1
    width = ((start + max(lengths) + chunk - 1) // chunk) * chunk
    if width > MAX_PROMPT + MAX_NEW:
        raise ValueError('Padded sequence exceeds model context')
    if buckets:
        width = next(n for n in buckets if n >= width)
    ids = np.zeros((GROUP, width), np.uint32)
    targets = np.zeros_like(ids)
    behavior = np.zeros_like(ids, np.float32)
    mask = np.zeros_like(ids, np.float32)
    for i, (generated, scores) in enumerate(zip(completions, old, strict=True)):
        tokens = np.asarray([*prompt, *generated])
        if tokens.ndim != 1 or tokens.dtype.kind not in 'ui' or tokens.min() < 0 or tokens.max() >= VOCAB:
            raise ValueError('Invalid token ID')
        lp = np.asarray(scores, np.float32)
        if lp.shape != (len(generated),) or not np.isfinite(lp).all() or lp.max() > 0:
            raise ValueError('Missing or invalid behavior log probabilities')
        end = start + len(generated)
        ids[i, :end] = tokens[:-1]
        targets[i, start:end] = generated
        behavior[i, start:end] = lp
        mask[i, start:end] = 1.
    return Group(ids, targets, behavior, mask, adv)


def groups(packet, checkpoint, chunk=128, *, current_step=None, buckets=None):
    if packet['split'] != 'train':
        raise ValueError('Training requires the train split')
    if packet["model"] != checkpoint["config"]["model"]:
        raise ValueError("Checkpoint model mismatch")
    step = checkpoint['step'] if current_step is None else current_step
    if not checkpoint['step'] <= packet['version'] <= step or packet['identity'] != checkpoint['config']['identity']:
        raise ValueError('Policy version or identity differs from the restored policy')
    if float(packet.get('temperature', TEMPERATURE)) != TEMPERATURE:
        raise ValueError('Unexpected sampling temperature')
    packed = []
    for i, (idx, prompt, samples, scores, rewards) in enumerate(zip(
            packet['ids'], packet['prompt_ids'], packet['tokens'], packet['old'], packet['rewards'], strict=True)):
        group = pack(prompt, samples, scores, rewards, chunk=chunk, buckets=buckets)
        if 'advantages' in packet and not np.allclose(group.advantage, packet['advantages'][i], atol=1e-6):
            raise ValueError('Reward and advantage mismatch')
        group.advantage = shaped_advantage(rewards, [len(t) for t in samples])
        packed.append((idx, group))
    if not packed:
        raise ValueError('Empty packet')
    return packed
