import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import init


class StateDecoder(nn.Module):
	"""Small conditional MLP decoder for proprioceptive state latents."""

	def __init__(
		self,
		latent_dim,
		state_dim,
		task_count=0,
		task_dim=0,
		hidden_dim=256,
		num_layers=3,
		activation="silu",
	):
		super().__init__()
		self.task_dim = task_dim if task_count > 0 else 0
		self._task_emb = (
			nn.Embedding(task_count, self.task_dim, max_norm=1)
			if self.task_dim > 0
			else None
		)
		act_cls = nn.Mish if activation.lower() == "mish" else nn.SiLU
		input_dim = latent_dim + self.task_dim
		layers = []
		dim = input_dim
		for _ in range(num_layers):
			layers += [
				nn.Linear(dim, hidden_dim),
				nn.LayerNorm(hidden_dim),
				act_cls(),
			]
			dim = hidden_dim
		self.trunk = nn.Sequential(*layers)
		self.state_head = nn.Linear(hidden_dim, state_dim)
		self.apply(init.weight_init)

	def task_emb(self, x, task):
		if self._task_emb is None:
			return x
		if isinstance(task, int):
			task = torch.tensor([task], device=x.device)
		emb = self._task_emb(task.long())
		if x.ndim == 3:
			emb = emb.unsqueeze(0).expand(x.shape[0], -1, -1)
		elif emb.shape[0] == 1 and x.shape[0] != 1:
			emb = emb.expand(x.shape[0], -1)
		return torch.cat([x, emb], dim=-1)

	def forward(self, z, task=None):
		z = self.task_emb(z, task)
		return self.state_head(self.trunk(z))


class MaskedRunningStateNormalizer(nn.Module):
	"""Per-dimension running normalizer that ignores padded state dimensions."""

	def __init__(self, state_dim, eps=1e-6):
		super().__init__()
		self.eps = eps
		self.register_buffer("count", torch.zeros(state_dim))
		self.register_buffer("mean", torch.zeros(state_dim))
		self.register_buffer("m2", torch.zeros(state_dim))

	@torch.no_grad()
	def update(self, x, mask):
		x = x.detach().reshape(-1, x.shape[-1]).float()
		mask = mask.detach().reshape(-1, mask.shape[-1]).float()
		batch_count = mask.sum(dim=0)
		valid = batch_count > 0
		if not valid.any():
			return
		batch_count_safe = batch_count.clamp_min(1)
		batch_mean = (x * mask).sum(dim=0) / batch_count_safe
		batch_m2 = ((x - batch_mean) ** 2 * mask).sum(dim=0)

		old_count = self.count.clone()
		total = old_count + batch_count
		total_safe = total.clamp_min(1)
		delta = batch_mean - self.mean
		new_mean = self.mean + delta * batch_count / total_safe
		new_m2 = (
			self.m2
			+ batch_m2
			+ delta ** 2 * old_count * batch_count / total_safe
		)
		self.mean[valid] = new_mean[valid]
		self.m2[valid] = new_m2[valid]
		self.count[valid] = total[valid]

	@property
	def std(self):
		var = self.m2 / self.count.clamp_min(1)
		std = torch.sqrt(var + self.eps)
		return torch.where(self.count > 0, std, torch.ones_like(std))

	def normalize(self, x):
		return (x - self.mean.to(x.device)) / self.std.to(x.device)

	def denormalize(self, x):
		return x * self.std.to(x.device) + self.mean.to(x.device)


def masked_smooth_l1_loss(pred, target, mask):
	loss = F.smooth_l1_loss(pred, target, reduction="none") * mask
	return loss.sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def make_state_comparison_video(
	pred_norm,
	target_norm,
	mask,
	max_dims=12,
	fps_frames=True,
):
	"""Render predicted-vs-target state traces and errors as RGB frames."""
	import matplotlib

	matplotlib.use("Agg")
	from matplotlib.backends.backend_agg import FigureCanvasAgg
	from matplotlib.figure import Figure

	pred_norm = pred_norm.detach().cpu()
	target_norm = target_norm.detach().cpu()
	mask = mask.detach().cpu().bool()
	valid_dims = torch.where(mask.any(dim=0))[0]
	if len(valid_dims) == 0:
		return None
	dims = valid_dims[:max_dims]
	pred = pred_norm[:, dims].numpy()
	target = target_norm[:, dims].numpy()
	err = np.abs(pred - target)
	mean_err = (
		(np.abs(pred_norm - target_norm) * mask.float()).sum(dim=-1)
		/ mask.float().sum(dim=-1).clamp_min(1)
	).numpy()
	frames = []
	horizon = pred.shape[0] - 1
	for t in range(pred.shape[0]):
		fig = Figure(figsize=(9, 5), dpi=120)
		canvas = FigureCanvasAgg(fig)
		gs = fig.add_gridspec(2, 2, height_ratios=[2.0, 1.0])
		ax_trace = fig.add_subplot(gs[0, :])
		ax_heat = fig.add_subplot(gs[1, 0])
		ax_err = fig.add_subplot(gs[1, 1])

		x = np.arange(t + 1)
		for i, dim in enumerate(dims.tolist()):
			alpha = 0.8 if i < 4 else 0.25
			ax_trace.plot(x, target[: t + 1, i], color="black", alpha=alpha, linewidth=1.2)
			ax_trace.plot(x, pred[: t + 1, i], color="tab:blue", alpha=alpha, linewidth=1.0, linestyle="--")
		ax_trace.set_title("Decoder imagination: normalized state traces")
		ax_trace.set_xlim(0, max(horizon, 1))
		ax_trace.set_xlabel("rollout step")
		ax_trace.set_ylabel("state value")
		ax_trace.grid(alpha=0.25)

		im = ax_heat.imshow(err.T, aspect="auto", interpolation="nearest", cmap="magma")
		ax_heat.axvline(t, color="cyan", linewidth=1)
		ax_heat.set_title("abs error by state dim")
		ax_heat.set_xlabel("rollout step")
		ax_heat.set_ylabel("dim index")
		ax_heat.set_yticks(np.arange(len(dims)))
		ax_heat.set_yticklabels([str(d) for d in dims.tolist()], fontsize=7)
		fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)

		ax_err.plot(np.arange(len(mean_err)), mean_err, color="tab:red", marker="o")
		ax_err.axvline(t, color="gray", linewidth=1)
		ax_err.set_title("mean abs error")
		ax_err.set_xlabel("rollout step")
		ax_err.grid(alpha=0.25)
		fig.tight_layout()
		canvas.draw()
		frame = np.asarray(canvas.buffer_rgba())[..., :3].copy()
		frames.append(frame)
	if fps_frames and len(frames) == 1:
		frames = frames * 2
	return np.stack(frames)
