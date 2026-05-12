class Trainer:
	"""Base trainer class for TD-MPC2."""

	def __init__(self, cfg, env, agent, buffer, logger):
		self.cfg = cfg
		self.env = env
		self.agent = agent
		self.buffer = buffer
		self.logger = logger
		print('Architecture:', self.agent.model)

	def eval(self):
		"""Evaluate a TD-MPC2 agent."""
		raise NotImplementedError

	def log_decoder_imagination(self, step, force=False):
		"""Log auxiliary decoder imagination video/panel when enabled."""
		if not self.cfg.get('decoder_enable', False):
			return
		if not force and (self.cfg.decoder_viz_freq <= 0 or step % self.cfg.decoder_viz_freq != 0):
			return
		if getattr(self.buffer, 'num_eps', 0) <= 0:
			return
		try:
			frames = self.agent.render_decoder_imagination(self.buffer)
			self.logger.log_decoder_imagination(frames, step)
		except Exception as e:
			print(f'Failed to render decoder imagination visualization: {e}')

	def train(self):
		"""Train a TD-MPC2 agent."""
		raise NotImplementedError
